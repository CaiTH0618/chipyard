"""Encoder for CNPU program images."""
import struct

from .contract import PROGRAM_TAG, SHAPED_PROGRAM_TAG, VALUES

LD, MXU, VPU, ST = range(4)
WEIGHTS, INPUT, WORK, OUTPUT, SHARED_BUS, SHARED_LOCAL, EVENT, KV_APPEND, ROPE = range(9)
HEADER = struct.Struct("<4sHHII")
ENTRY = struct.Struct("<HHIII")
DMA_BASE = struct.Struct("<QII")
DMA_DIM = struct.Struct("<HHI")
DMA_COPY_1D = VALUES["DMA_COPY_FIRST"]
DMA_COPY_2D = DMA_COPY_1D + 1
PROGRAM_MAGIC = VALUES["PROGRAM_MAGIC"].to_bytes(4, "little")
assert (HEADER.size, ENTRY.size) == (VALUES["PROGRAM_HEADER_BYTES"], VALUES["PROGRAM_ENTRY_BYTES"])


def read_header(image, program_tag=None):
    if len(image) < HEADER.size:
        raise ValueError("truncated CNPU program header")
    magic, reserved, count, directory, tag = HEADER.unpack_from(image)
    if ((magic, reserved, directory) != (PROGRAM_MAGIC, 0, HEADER.size)
            or tag not in ((PROGRAM_TAG, SHAPED_PROGRAM_TAG) if program_tag is None else (program_tag,))):
        raise ValueError("incompatible CNPU program header; recompile from the source export")
    if not count or directory + count * ENTRY.size > len(image):
        raise ValueError("invalid CNPU program directory range")
    return count, directory


class Program:
    def __init__(self, target, *, shared=False, shape_policy="fixed", shaped_pipeline=True):
        self.target = target
        self.shared = shared
        self.shape_policy = shape_policy
        self.shaped_pipeline = shaped_pipeline
        self.staged_loads = {}
        self.staged_stores = {}
        self.resident_loads = {}
        self.events = {}
        self.streams = [[] for _ in range(4)]
        self.descriptors = bytearray()
        self.relocations = []
        self._mxu_config = [None] * (VALUES["MXU_CFG_LAST"] + 1)

    def emit(self, stream, opcode, payload=0):
        if not 0 <= payload < 1 << 56:
            raise ValueError("instruction payload overflow")
        self.streams[stream].append(opcode | payload << 8)

    def wait(self, stream, producer, count, counter=0):
        if count:
            self.emit(stream, VALUES["WAIT"], producer | counter << 16 | count << 24)

    def post(self, stream, counter=0):
        self.emit(stream, VALUES["POST"], counter)

    def shared_event(self, stream, event, *, target=None):
        self.events[stream, len(self.streams[stream])] = event
        opcode = VALUES["POST_SHARED"] if target is None else VALUES["WAIT_SHARED"]
        self.emit(stream, opcode, 0 if target is None else target << 24)

    def vector(self, opcode, reg, length, operands, *, wide=False):
        self.emit(VPU, opcode, reg | length << 6 | int(wide) << 22 | operands << 24)

    def _mxu_cfg(self, index, value):
        if self._mxu_config[index] != value:
            self.emit(MXU, VALUES["MXU_CFG"], index | value << 8)
            self._mxu_config[index] = value

    def mxu_run(self, a, b, c, *, rows, cols, k, a_pitch, b_n, b_k, c_pitch,
                group_pitch=0, initial=0, initial_mode=0, initial_pitch=0,
                fp32=False, reuse=0, a_k=2, geometry=0, halo=(), pixel_pitch=0):
        from .mxu_run import decode_run
        if self.target.shaped:
            raise ValueError("legacy MXU lowering selected for the shaped target")
        if any(address < 0 or address >= 1 << 19 or address % 2 for address in (a, b, c)):
            raise ValueError("invalid MXU_RUN address encoding")
        if any(not 0 < size <= 65535 for size in (rows, cols, k)):
            raise ValueError("invalid MXU_RUN dimensions")
        mode = bool(group_pitch) | initial_mode << 1 | int(fp32) << 3 | reuse << 4 | geometry << 6
        config = (0, a_pitch, a_k, b_n, b_k, rows | cols << 16, k,
                  c_pitch, mode, initial, initial_pitch, group_pitch)
        if geometry:
            offsets = tuple(base - a for base in halo)
            if len(offsets) != 2 or any(not -(1 << 31) <= d < 1 << 31 for d in offsets):
                raise ValueError("invalid MXU_RUN halo offsets")
            config += tuple(d & 0xffffffff for d in offsets) + (pixel_pitch,)
        payload = (a >> 1) | (b >> 1) << 18 | (c >> 1) << 36
        decode_run(self.target, config, payload)
        for index, value in enumerate(config[1:], 1):
            self._mxu_cfg(index, value)
        self.emit(MXU, VALUES["MXU_RUN"], payload)

    def mxu_shaped(self, a, b, c, *, rows, cols, k, a_k, b_k, c_pitch, shape=None,
                   initial=0, initial_mode=0, initial_pitch=0, fp32=False, reuse=0):
        from .mxu_run import decode_run
        if any(address < 0 or address >= 1 << 19 or address % 2 for address in (a, b, c)):
            raise ValueError("invalid shaped MXU address")
        if not self.target.shaped or any(not 0 < size <= 65535 for size in (rows, cols, k)):
            raise ValueError("invalid shaped MXU target or dimensions")
        if shape is None:
            from .shape_policy import select_shape
            shape = select_shape(rows, cols, k, 4 if fp32 else 2, initial_mode) if self.shape_policy == "adaptive" else 0
        if shape not in (0, 1, 2):
            raise ValueError("invalid shaped MXU tile")
        mode = initial_mode << 1 | int(fp32) << 3 | reuse << 4
        config = (0, 2, a_k, 2, b_k, rows | cols << 16, k, c_pitch, mode, initial, initial_pitch, 0)
        payload = (a >> 1) | (b >> 1) << 18 | (c >> 1) << 36 | shape << 54
        decode_run(self.target, config, payload)
        for index, value in enumerate(config[1:11], 1):
            self._mxu_cfg(index, value)
        self.emit(MXU, VALUES["MXU_RUN_SHAPED"], payload)

    def dma(self, stream, region, bus, local, size, *, rows=1, local_pitch=0, bus_pitch=0, stage=False, resident=False):
        beat = self.target.shared_spm_beat if self.shared else self.target.dma_beat
        capacity = self.target.shared_spm_bytes if self.shared else self.target.spad_bytes
        if (stream not in (LD, ST) or min(bus, local) < 0 or size <= 0
                or any(value % beat for value in (bus, local, size, local_pitch, bus_pitch))
                or not 1 <= rows <= 65535
                or rows > 1 and min(local_pitch, bus_pitch) < size
                or local + (rows - 1) * local_pitch + size > capacity):
            raise ValueError("invalid DMA span or alignment")
        offset = len(self.descriptors)
        self.relocations.append((offset, region, bus))
        if stage or resident:
            if self.shared or resident and (stage or stream != LD):
                raise ValueError("invalid staging mode for DMA transfer")
            accesses = self.resident_loads if resident else (
                self.staged_loads if stream == LD else self.staged_stores)
            accesses[len(self.streams[stream])] = (offset, region, bus, size, rows, bus_pitch)
        if self.shared:
            self.relocations.append((offset + 8, SHARED_LOCAL, local))
        self.descriptors.extend(DMA_BASE.pack(0, 0 if self.shared else local, size))
        if rows > 1:
            self.descriptors.extend(DMA_DIM.pack(rows, local_pitch // beat, bus_pitch // beat))
        self.emit(stream, DMA_COPY_2D if rows > 1 else DMA_COPY_1D, offset)

    def seal(self):
        kinds = [i for i in range(4) if not self.shared or self.streams[i]]
        if not kinds or self.shared and any(i not in (LD, ST) for i in kinds):
            raise ValueError("invalid SharedSPM program streams")
        streams = [self.streams[i] or [VALUES["POST"] | 7 << 8] for i in kinds]
        start = HEADER.size + len(streams) * ENTRY.size
        descriptor_base = start + 8 * sum(map(len, streams))
        result = bytearray(HEADER.pack(PROGRAM_MAGIC, 0, len(streams), HEADER.size, self.target.program_tag))
        for kind, stream in zip(kinds, streams, strict=True):
            result.extend(ENTRY.pack(kind + 1, 0, start, len(stream) * 8, 0))
            start += len(stream) * 8
        events = []
        for kind, stream in zip(kinds, streams, strict=True):
            for index, word in enumerate(stream):
                if (kind, index) in self.events:
                    events.append((len(result) + 1, EVENT, self.events[kind, index]))
                if self.shared and word & 255 == VALUES["WAIT"]:
                    producer = (word >> 8) & 0xffff
                    word = (word & ~(0xffff << 8)) | kinds.index(producer) << 8
                if word & 255 in (DMA_COPY_1D, DMA_COPY_2D):
                    word += descriptor_base << 8
                result.extend(struct.pack("<Q", word))
        result.extend(self.descriptors)
        relocations = [(descriptor_base + offset, region, addend)
                       for offset, region, addend in self.relocations]
        return result, relocations + events
