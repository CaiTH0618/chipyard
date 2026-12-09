"""Encoder for the core subset of CNPU program format 2."""
import struct

LD, MXU, VPU, ST = range(4)
WEIGHTS, INPUT, WORK, OUTPUT, SHARED_BUS, SHARED_LOCAL, EVENT = range(7)
HEADER = struct.Struct("<4sHHII")
ENTRY = struct.Struct("<HHIII")
DMA_BASE = struct.Struct("<QII")
DMA_DIM = struct.Struct("<HHI")


class Program:
    def __init__(self, target, *, shared=False):
        self.target = target
        self.shared = shared
        self.staged_loads = {}
        self.staged_stores = {}
        self.resident_loads = {}
        self.events = {}
        self.streams = [[] for _ in range(4)]
        self.descriptors = bytearray()
        self.relocations = []

    def emit(self, stream, opcode, payload=0):
        if not 0 <= payload < 1 << 56:
            raise ValueError("instruction payload overflow")
        self.streams[stream].append(opcode | payload << 8)

    def wait(self, stream, producer, count, counter=0):
        if count:
            self.emit(stream, 0x10, producer | counter << 16 | count << 24)

    def post(self, stream, counter=0):
        self.emit(stream, 0x18, counter)

    def shared_event(self, stream, event, *, target=None):
        self.events[stream, len(self.streams[stream])] = event
        self.emit(stream, 0x19 if target is None else 0x11, 0 if target is None else target << 24)

    def vector(self, opcode, reg, length, operands, *, wide=False):
        self.emit(VPU, opcode, reg | length << 6 | int(wide) << 22 | operands << 24)

    def mxu_strides(self, a_m, b_n, *, b_k=2):
        for index, value in enumerate((1, a_m, 2, b_n, b_k)):
            self.emit(MXU, 0x41, index | value << 8)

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
        self.emit(stream, 0x21 if rows > 1 else 0x20, offset)

    def seal(self):
        kinds = [i for i in range(4) if not self.shared or self.streams[i]]
        if not kinds or self.shared and any(i not in (LD, ST) for i in kinds):
            raise ValueError("invalid SharedSPM program streams")
        streams = [self.streams[i] or [0x18 | 7 << 8] for i in kinds]
        start = HEADER.size + len(streams) * ENTRY.size
        descriptor_base = start + 8 * sum(map(len, streams))
        result = bytearray(HEADER.pack(b"CNPU", 2, len(streams), HEADER.size, 0))
        for kind, stream in zip(kinds, streams, strict=True):
            result.extend(ENTRY.pack(kind + 1, 0, start, len(stream) * 8, 0))
            start += len(stream) * 8
        events = []
        for kind, stream in zip(kinds, streams, strict=True):
            for index, word in enumerate(stream):
                if (kind, index) in self.events:
                    events.append((len(result) + 1, EVENT, self.events[kind, index]))
                if self.shared and word & 255 == 0x10:
                    producer = (word >> 8) & 0xffff
                    word = (word & ~(0xffff << 8)) | kinds.index(producer) << 8
                if word & 255 in (0x20, 0x21):
                    word += descriptor_base << 8
                result.extend(struct.pack("<Q", word))
        result.extend(self.descriptors)
        relocations = [(descriptor_base + offset, region, addend)
                       for offset, region, addend in self.relocations]
        return result, relocations + events
