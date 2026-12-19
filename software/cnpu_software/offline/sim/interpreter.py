"""Functional interpreter for the Quad inference subset of CNPU ISA v2."""
from dataclasses import dataclass
import random
import struct

import numpy as np

from ..backend.mxu_run import decode_run, write_config
from ..backend.audit import private_end
from ..backend.contract import VALUES
from ..backend.program import DMA_COPY_1D, DMA_COPY_2D, ENTRY, SHARED_BUS, read_header
from . import vector as vector_isa
from .sync_checker import GroupSync, SHARED_MEMBER


def accumulate_products(a, b, initial):
    """Reduce adjacent products like the four-lane RTL tree."""
    k = a.shape[1]
    products = a.astype(np.float32)[:, None, :] * b.astype(np.float32)[None, :, :]
    complete = k // 4 * 4
    sums = products[..., :complete:4] + products[..., 1:complete:4]
    sums += products[..., 2:complete:4] + products[..., 3:complete:4]
    if complete < k:
        tail = products[..., complete]
        if k - complete >= 2:
            tail = tail + products[..., complete + 1]
        if k - complete == 3:
            tail = tail + products[..., complete + 2]
        sums = np.concatenate((sums, tail[..., None]), axis=2)
    return np.add.accumulate(np.concatenate((initial[..., None], sums), axis=2), axis=2)[..., -1]


@dataclass
class Decoded:
    streams: list
    copies: dict
    offsets: list
    shared: bool


class Interpreter:
    def __init__(self, target, regions, *, shared_spm=None):
        self.target = target
        self.regions = [memoryview(region) for region in regions]
        self.bases = []
        self.shared_spm = memoryview(bytearray(target.shared_spm_bytes) if shared_spm is None else shared_spm)
        if len(self.shared_spm) != target.shared_spm_bytes:
            raise ValueError("incorrect SharedSPM arena size")
        address = target.hbm_base
        for region in self.regions:
            address = (address + 63) // 64 * 64
            self.bases.append(address)
            address += len(region)
        if address > target.hbm_base + target.hbm_bytes:
            raise ValueError("simulated regions exceed the HBM window")

    def decode(self, image, address_sites, *, lease=None, shared=False, local_sites=(), event_sites=(), event_range=None):
        count, directory = read_header(image, self.target.program_tag)
        if count not in ((1, 2) if shared else (4,)):
            raise ValueError("invalid CNPU program header")
        if event_range is None:
            event_range = (0, self.target.global_events) if lease is not None else (0, 0)
        event_base, event_count = event_range
        if not 0 <= event_base <= event_base + event_count <= self.target.global_events:
            raise ValueError("invalid event range")
        if shared and lease is None:
            raise ValueError("SharedSPM program requires a lease")
        if lease is not None:
            lease.values(self.target, 0, 1)
        streams, offsets, directory_ids = [[] for _ in range(4)], [0] * 4, []
        code_end = directory + count * ENTRY.size
        for entry in range(count):
            kind, instance, start, size, reserved = ENTRY.unpack_from(image, directory + ENTRY.size * entry)
            allowed = (1, 4) if shared else (entry + 1,)
            if (kind not in allowed or kind - 1 in directory_ids or instance or reserved or start != code_end
                    or not size or size % 8 or start + size > len(image)):
                raise ValueError("invalid subprogram directory")
            code_end = start + size
            directory_ids.append(kind - 1)
            offsets[kind - 1] = start
            streams[kind - 1] = [(word & 255, word >> 8) for word, in
                                 struct.iter_unpack("<Q", image[start:code_end])]
        beat = self.target.shared_spm_beat if shared else self.target.dma_beat
        copies, descriptor_sizes = {}, {}
        event_references = set()
        dma = {DMA_COPY_1D, DMA_COPY_2D}
        vector = {VALUES[name] for name in ("VLD", "VST", "VFILL", "VCVT", "VADD", "VSUB", "VMUL", "VMIN", "VMAX",
                                             "VFLUT", "VFLUT_LOAD", "VRSQRT", "VNORM")}
        legal = (dma, {VALUES["MXU_CFG"], VALUES["MXU_RUN_SHAPED" if self.target.shaped else "MXU_RUN"]}, vector, dma)
        for stream, instructions in enumerate(streams):
            for index, (opcode, payload) in enumerate(instructions):
                if opcode == VALUES["WAIT"]:
                    producer = payload & 0xffff
                    if producer >= count or (payload >> 16) & 255 >= 8:
                        raise ValueError("invalid WAIT counter")
                    instructions[index] = opcode, (payload & ~0xffff) | directory_ids[producer]
                elif opcode == VALUES["POST"]:
                    if payload >= 8:
                        raise ValueError("invalid POST counter")
                elif opcode in (VALUES["WAIT_SHARED"], VALUES["POST_SHARED"]):
                    event_references.add(offsets[stream] + index * 8 + 1)
                    if (not event_base <= (payload & 0xffff) < event_base + event_count
                            or (payload >> 16 & 255) or opcode == VALUES["POST_SHARED"] and payload >> 16):
                        raise ValueError("invalid global event")
                elif opcode not in legal[stream]:
                    raise ValueError(f"unsupported opcode {opcode:#x} for stream {stream}")
                elif opcode in (DMA_COPY_1D, DMA_COPY_2D):
                    end = payload + (24 if opcode == DMA_COPY_2D else 16)
                    if payload not in address_sites or end > len(image):
                        raise ValueError("invalid DMA descriptor")
                    descriptor_sizes[payload] = end
                    address, local, size = struct.unpack_from("<QII", image, payload)
                    region = address_sites[payload]
                    rows, local_pitch, bus_pitch = 1, 0, 0
                    if opcode == DMA_COPY_2D:
                        rows, local_stride, bus_stride = struct.unpack_from("<HHI", image, payload + 16)
                        local_pitch, bus_pitch = local_stride * beat, bus_stride * beat
                    if (not rows or not size or any(x % beat for x in (address, local, size))
                            or rows > 1 and min(local_pitch, bus_pitch) < size):
                        raise ValueError("invalid DMA span or alignment")
                    bus_end = address + (rows - 1) * bus_pitch + size
                    local_end = local + (rows - 1) * local_pitch + size
                    if region == SHARED_BUS:
                        if shared or lease is None or not lease.base <= address < bus_end <= lease.base + lease.size:
                            raise ValueError("core DMA outside SharedSPM lease")
                        bus = address - self.target.shared_spm_base
                    else:
                        if not 0 <= region < len(self.regions):
                            raise ValueError("invalid HBM region")
                        base = self.bases[region]
                        if not base <= address < bus_end <= base + len(self.regions[region]):
                            raise ValueError("DMA span outside bound HBM region")
                        if stream == 3 and self.regions[region].readonly:
                            raise ValueError("DMA store to read-only HBM")
                        bus = address - base
                    if shared:
                        origin = self.target.shared_spm_base
                        if not lease.base <= origin + local < origin + local_end <= lease.base + lease.size:
                            raise ValueError("SharedSPM DMA outside SharedSPM lease")
                    elif local_end > self.target.spad_bytes:
                        raise ValueError("DMA exceeds private Scratchpad")
                    copies[stream, opcode, payload] = region, bus, local, size, rows, local_pitch, bus_pitch
        if descriptor_sizes.keys() != address_sites.keys():
            raise ValueError("unused relocation")
        if set(local_sites) != ({site + 8 for site in descriptor_sizes} if shared else set()):
            raise ValueError("incorrect SharedSPM local relocations")
        if set(event_sites) != event_references:
            raise ValueError("incorrect event relocations")
        for start, end in sorted(descriptor_sizes.items()):
            if start != code_end:
                raise ValueError("invalid descriptor layout")
            code_end = end
        if code_end != len(image):
            raise ValueError("unexpected bytes after program")
        private_end(image, self.target, shared=shared)
        return Decoded(streams, copies, offsets, shared)

    def group_members(self, programs, shared):
        members = dict(programs)
        shared_programs = shared if isinstance(shared, dict) else ({0: shared} if shared is not None else {})
        for index, program in shared_programs.items():
            if not 0 <= index < self.target.shared_spm_dmas or not program.shared:
                raise ValueError("invalid SharedSPM member")
            members[(SHARED_MEMBER, index)] = program
        return members

    def audit_group(self, programs, output_region, output_offset, output_bytes, *, inputs=None, shared=None,
                    extra_outputs=(), temporaries=()):
        if not programs or any(not 0 <= core < self.target.cores for core in programs):
            raise ValueError("invalid group members")
        end = output_offset + output_bytes
        beat = self.target.dma_beat
        if (output_offset < 0 or output_bytes <= 0 or output_offset % beat or output_bytes % beat
                or end > len(self.regions[output_region])):
            raise ValueError("invalid group output range")
        outputs = [(output_region, output_offset, end), *extra_outputs, *temporaries]
        writes = [[] for _ in outputs]
        members = self.group_members(programs, shared)
        for core, decoded in members.items():
            streams, copies = decoded.streams, decoded.copies
            for stream in (0, 3):
                for opcode, payload in streams[stream]:
                    if opcode not in (DMA_COPY_1D, DMA_COPY_2D):
                        continue
                    region, bus, _, size, rows, _, pitch = copies[stream, opcode, payload]
                    if region == SHARED_BUS:
                        continue
                    if stream == 0 and region != output_region and inputs is None:
                        continue
                    for row in range(rows):
                        start, stop = bus + row * pitch, bus + row * pitch + size
                        if stream == 3:
                            for index, (target_region, lo, hi) in enumerate(outputs):
                                if region == target_region and lo <= start < stop <= hi:
                                    writes[index].append((start, stop, core))
                                    break
                            else:
                                raise ValueError(f"core {core} writes outside the stage output")
                        else:
                            if not extra_outputs and region == output_region and start < end and stop > output_offset:
                                raise ValueError(f"core {core} reads the stage output before commit")
                            if inputs is not None and not any(
                                    region == entry and lo <= start <= stop <= hi for entry, lo, hi in inputs):
                                raise ValueError(f"core {core} reads outside the stage inputs")
        for (region, cursor, end), entries in zip(outputs, writes, strict=True):
            if (region, cursor, end) in temporaries:
                # Temporary data can be rewritten, but each core owns its own range.
                high = cursor
                owner = None
                for start, stop, core in sorted(set(entries)):
                    if start < high and core != owner:
                        raise ValueError(f"core {core} writes another core's temporary data")
                    if stop > high:
                        high, owner = stop, core
                continue
            for start, stop, core in sorted(entries):
                if start < cursor:
                    raise ValueError(f"core {core} has an overlapping or out-of-range DMA write")
                if start > cursor or stop > end:
                    raise ValueError(f"core {core} has a gap or an out-of-range DMA write")
                cursor = stop
            if cursor != end:
                raise ValueError("incomplete stage output")

    def execute_group(self, programs, *, shared=None, seed=0):
        for _ in self.iterate_segment(programs, shared=shared, seed=seed):
            pass

    def iterate_segment(self, programs, *, shared=None, seed=0):
        """Advance one segment with a fresh local event domain per invocation."""
        members = self.group_members(programs, shared)
        owners, flows = {}, []
        shared_access = shared is not None
        for member, program in members.items():
            if program.shared != isinstance(member, tuple):
                raise ValueError("invalid group member")
            shared_access |= any(copy[0] == SHARED_BUS for copy in program.copies.values())
            for stream, instructions in enumerate(program.streams):
                if instructions:
                    flows.append((member, stream))
                for opcode, payload in instructions:
                    shared_access |= opcode in (VALUES["WAIT_SHARED"], VALUES["POST_SHARED"])
                    if opcode == VALUES["POST_SHARED"] and owners.setdefault(payload, (member, stream)) != (member, stream):
                        raise ValueError(f"global event {payload} has multiple producers")
        sync = GroupSync(flows, self.target.global_events, self.target.shared_spm_beat) if shared_access else None
        rng = random.Random(seed)
        order = list(members)
        rng.shuffle(order)
        workers = {member: self._run(members[member], member, sync, rng) for member in order}
        while workers:
            progress = False
            waiting = []
            for member, worker in list(workers.items()):
                try:
                    advanced, stalls = next(worker)
                    progress |= advanced
                    waiting.extend(stalls)
                except StopIteration:
                    del workers[member]
                    progress = True
                except (ValueError, KeyError) as error:
                    raise ValueError(f"member {member}: {error}") from error
            if not progress:
                raise ValueError(f"WAIT deadlock: {'; '.join(waiting)}")
            yield True

    def execute(self, decoded):
        self.execute_group({0: decoded})

    def _run(self, decoded, member, sync, rng):
        streams, copies = decoded.streams, decoded.copies
        m, n, _ = self.target.mxu_shape
        spad = None if decoded.shared else np.full(self.target.spad_bytes // 2, np.nan, dtype="<f2")
        raw = self.shared_spm if decoded.shared else memoryview(spad).cast("B")
        order = list(range(4))
        if sync is not None:
            rng.shuffle(order)
        dma_delays = {}
        config = [0] * (VALUES["MXU_CFG_LAST"] + 1)
        regs, luts = {}, {}
        pcs = [0] * 4
        counters = [[0] * 8 for _ in streams]

        def span(base, length, beat, alignment):
            if base % alignment or ((base + length + beat - 1) // beat) * beat > len(raw):
                raise ValueError("invalid scratchpad operand span")

        def read_reg(index, length, dtype):
            if index not in regs or len(regs[index]) < length or regs[index].dtype != dtype:
                raise ValueError("invalid VPU source register or length")
            return regs[index][:length]

        while True:
            pending = False
            advanced = False
            stalls = []
            for stream in order:
                instructions = streams[stream]
                pc = pcs[stream]
                if pc == len(instructions):
                    continue
                pending = True
                opcode, payload = instructions[pc]
                address = decoded.offsets[stream] + pc * 8
                flow = member, stream
                if opcode == VALUES["WAIT"]:
                    producer, counter, target = payload & 0xffff, (payload >> 16) & 255, payload >> 24
                    current = counters[producer][counter]
                    if current < target:
                        stalls.append(f"{member}/{stream} PC {address:#x} local {producer}:{counter} {current}/{target}")
                        continue
                    if sync is not None and target:
                        sync.wait(flow, sync.local[member, producer, counter][target - 1])
                elif opcode == VALUES["POST"]:
                    counters[stream][payload] += 1
                    if sync is not None:
                        sync.publish(flow, sync.local.setdefault((member, stream, payload), []))
                elif opcode in (VALUES["WAIT_SHARED"], VALUES["POST_SHARED"]):
                    event = payload & 0xffff
                    if sync is None:
                        raise ValueError(f"event {event} at PC {address:#x} requires a group producer")
                    releases = sync.events[event]
                    if opcode == VALUES["POST_SHARED"]:
                        if len(releases) == 0xffffffff:
                            raise ValueError("event counter overflow")
                        sync.publish(flow, releases)
                    else:
                        target = payload >> 24
                        if len(releases) < target:
                            stalls.append(f"{member}/{stream} PC {address:#x} event {event} {len(releases)}/{target}")
                            continue
                        if target:
                            sync.wait(flow, releases[target - 1])
                elif opcode in (DMA_COPY_1D, DMA_COPY_2D):
                    region, bus, local, size, rows, ls, bs = copies[stream, opcode, payload]
                    if decoded.shared or region == SHARED_BUS:
                        if stream not in dma_delays:
                            dma_delays[stream] = rng.randrange(3)
                        if dma_delays[stream]:
                            dma_delays[stream] -= 1
                            advanced = True
                            continue
                        del dma_delays[stream]
                        start, pitch = (local, ls) if decoded.shared else (bus, bs)
                        write = (stream == 0) if decoded.shared else (stream == 3)
                        if rows == 1 or pitch == size:
                            sync.access(flow, address, write, start, start + rows * size)
                        else:
                            for row in range(rows):
                                sync.access(flow, address, write, start + row * pitch, start + row * pitch + size)
                    memory = self.shared_spm if region == SHARED_BUS else self.regions[region]
                    for row in range(rows):
                        dest, source = local + row * ls, bus + row * bs
                        if stream == 0:
                            raw[dest:dest + size] = memory[source:source + size]
                        else:
                            memory[source:source + size] = raw[dest:dest + size]
                elif opcode == VALUES["MXU_CFG"]:
                    write_config(config, payload & 255, payload >> 8)
                elif opcode == VALUES["MXU_RUN_SHAPED" if self.target.shaped else "MXU_RUN"]:
                    run = decode_run(self.target, config, payload)
                    dtype = "<f4" if run.output_bytes == 4 else "<f2"
                    # Form views per microblock even when zero strides make a large shape legal.
                    for row in range(0, run.rows, m):
                        rows = min(m, run.rows - row)
                        if not run.geometry:
                            av = np.ndarray((rows, run.k), dtype="<f2", buffer=raw,
                                            offset=run.a + row * run.a_m, strides=(run.a_m, run.a_k))
                        if run.initial_mode == 1:
                            bias = spad[run.initial // 2:run.initial // 2 + run.cols]
                            initial = np.broadcast_to(bias, (rows, run.cols)).astype(np.float32)
                        elif run.initial_mode == 2:
                            initial = np.ndarray((rows, run.cols), dtype="<f4", buffer=raw,
                                                 offset=run.initial + row * run.initial_pitch,
                                                 strides=(run.initial_pitch, 4))
                        else:
                            initial = np.zeros((rows, run.cols), dtype=np.float32)
                        output = np.ndarray((rows, run.cols), dtype=dtype, buffer=raw,
                                            offset=run.c + row * run.c_pitch,
                                            strides=(run.c_pitch, run.output_bytes))
                        for col in range(0, run.cols, n):
                            cols = min(n, run.cols - col)
                            columns = slice(col, col + cols)
                            b_offset = run.b + (col // n * run.group_pitch if run.packed else col * run.b_n)
                            b_strides = (2, 2 * n) if run.packed else (run.b_n, run.b_k)
                            value = initial[:, columns]
                            if not run.geometry:
                                bv = np.ndarray((cols, run.k), dtype="<f2", buffer=raw,
                                                offset=b_offset, strides=b_strides)
                                if self.target.shaped:
                                    for step in range(run.k):
                                        value = value + av[:, step, None].astype(np.float32) * bv[None, :, step].astype(np.float32)
                                else:
                                    value = accumulate_products(av, bv, value)
                            else:
                                for ky, base in enumerate(run.halo):
                                    for kx in range(3):
                                        tap = 3 * ky + kx
                                        offset = base + row * run.a_m + kx * run.pixel_pitch
                                        if run.geometry == 2:
                                            a_lane = np.ndarray((rows, cols), "<f2", raw, offset + 2 * col,
                                                                (run.a_m, 2))
                                            b_lane = np.ndarray((cols,), "<f2", raw, b_offset + 16 * tap)
                                            value = value + a_lane.astype(np.float32) * b_lane.astype(np.float32)
                                        else:
                                            a_tap = np.ndarray((rows, run.k), "<f2", raw, offset, (run.a_m, 2))
                                            b_tap = np.ndarray((cols, run.k), "<f2", raw,
                                                               b_offset + 16 * tap * run.k, (2, 16))
                                            value = accumulate_products(a_tap, b_tap, value)
                            output[:, columns] = value
                elif opcode == VALUES["VNORM"]:
                    if payload & 0xffffff:
                        raise ValueError("invalid VNORM operands")
                    vector_isa.normalize(raw, payload >> 24, self.target, span)
                elif opcode == VALUES["VFLUT_LOAD"]:
                    if payload & 0xfffffe:
                        raise ValueError("invalid VFLUT_LOAD operands")
                    offset = payload >> 24
                    beat = self.target.vpu_read_beat
                    span(offset, 1040, beat, beat)
                    luts[payload & 1] = vector_isa.read_lut(raw, offset)
                else:
                    dst, vl, upper = payload & 63, (payload >> 6) & 0xffff, payload >> 24
                    fmt = (payload >> 22) & 3
                    dtype = np.dtype("<f4" if fmt == 1 else "<f2")
                    value_bytes = dtype.itemsize
                    if (fmt > 1 or dst >= self.target.vpu_regs
                            or not 0 < vl <= self.target.vpu_reg_bytes // value_bytes):
                        raise ValueError("invalid VPU operand")
                    if opcode in (VALUES["VLD"], VALUES["VST"]):
                        beat = self.target.vpu_read_beat if opcode == VALUES["VLD"] else self.target.vpu_write_beat
                        span(upper, vl * value_bytes, beat, beat)
                        vector = np.frombuffer(raw, dtype=dtype, count=vl, offset=upper)
                        if opcode == VALUES["VLD"]:
                            regs[dst] = vector.copy()
                        else:
                            vector[:] = read_reg(dst, vl, dtype)
                    elif opcode == VALUES["VFILL"]:
                        literal = upper.to_bytes(4, "little")
                        if fmt == 0 and upper >> 16:
                            raise ValueError("invalid FP16 literal")
                        regs[dst] = np.full(vl, np.frombuffer(literal, dtype=dtype, count=1)[0], dtype=dtype)
                    elif opcode == VALUES["VCVT"]:
                        lhs, src_fmt = upper & 63, upper >> 6
                        if src_fmt not in (0, 1) or src_fmt == fmt or dst == lhs:
                            raise ValueError("invalid VCVT operands")
                        regs[dst] = read_reg(lhs, vl, np.dtype("<f4" if src_fmt else "<f2")).astype(dtype)
                    elif opcode == VALUES["VFLUT"]:
                        slot = upper >> 6
                        if fmt or slot not in luts:
                            raise ValueError("invalid VFLUT operands or table slot")
                        regs[dst] = vector_isa.apply_lut(luts[slot], read_reg(upper & 63, vl, dtype))
                    elif opcode == VALUES["VRSQRT"]:
                        if fmt != 1 or upper >= 64:
                            raise ValueError("invalid VRSQRT operands")
                        regs[dst] = np.float32(1) / np.sqrt(read_reg(upper, vl, dtype))
                    else:
                        lhs, rhs, mode = upper & 63, (upper >> 6) & 63, upper >> 14
                        widen_lhs, widen_rhs = bool(upper & 0x1000), bool(upper & 0x2000)
                        if (mode not in (0, 1, 2) or (mode == 2 and (rhs or widen_rhs))
                                or ((widen_lhs or widen_rhs) and fmt != 1)):
                            raise ValueError("unsupported VPU binary operands")
                        half = np.dtype("<f2")
                        left = read_reg(lhs, vl, half if widen_lhs else dtype).astype(dtype, copy=False)
                        right = dtype.type(0) if mode == 2 else read_reg(
                            rhs, 1 if mode == 1 else vl, half if widen_rhs else dtype).astype(dtype, copy=False)
                        if opcode == VALUES["VADD"]:
                            value = left + right
                        elif opcode == VALUES["VSUB"]:
                            value = left - right
                        elif opcode == VALUES["VMUL"]:
                            value = left * right
                        else:
                            value = (np.maximum if opcode == VALUES["VMAX"] else np.minimum)(left, right)
                            mixed_zeros = (left == 0) & (right == 0) & (np.signbit(left) != np.signbit(right))
                            value[mixed_zeros] = 0.0 if opcode == VALUES["VMAX"] else -0.0
                        regs[dst] = value
                pcs[stream] += 1
                advanced = True
            if not pending:
                return
            yield advanced, stalls
