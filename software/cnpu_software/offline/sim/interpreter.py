"""Functional interpreter for the Quad inference subset of CNPU ISA v2."""
from dataclasses import dataclass
import random
import struct

import numpy as np

from ..backend.audit import private_end
from ..backend.program import SHARED_BUS
from .sync_checker import GroupSync, SHARED_MEMBER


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
        magic, version, count, directory, reserved = struct.unpack_from("<4sHHII", image)
        if ((magic, version, directory, reserved) != (b"CNPU", 2, 16, 0)
                or count not in ((1, 2) if shared else (4,))):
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
        code_end = 16 + count * 16
        for entry in range(count):
            kind, instance, start, size, reserved = struct.unpack_from("<HHIII", image, 16 + 16 * entry)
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
        legal = ({0x20, 0x21}, {0x30, 0x40, 0x41, 0x50}, {0x60, 0x61, 0x62, 0x63, 0x68, 0x6A, 0x6B, 0x6C}, {0x20, 0x21})
        for stream, instructions in enumerate(streams):
            for index, (opcode, payload) in enumerate(instructions):
                if opcode == 0x10:
                    producer = payload & 0xffff
                    if producer >= count or (payload >> 16) & 255 >= 8:
                        raise ValueError("invalid WAIT counter")
                    instructions[index] = opcode, (payload & ~0xffff) | directory_ids[producer]
                elif opcode == 0x18:
                    if payload >= 8:
                        raise ValueError("invalid POST counter")
                elif opcode in (0x11, 0x19):
                    event_references.add(offsets[stream] + index * 8 + 1)
                    if (not event_base <= (payload & 0xffff) < event_base + event_count
                            or (payload >> 16 & 255) or opcode == 0x19 and payload >> 16):
                        raise ValueError("invalid global event")
                elif opcode not in legal[stream]:
                    raise ValueError(f"unsupported opcode {opcode:#x} for stream {stream}")
                elif opcode in (0x20, 0x21):
                    end = payload + (24 if opcode == 0x21 else 16)
                    if payload not in address_sites or end > len(image):
                        raise ValueError("invalid DMA descriptor")
                    descriptor_sizes[payload] = end
                    address, local, size = struct.unpack_from("<QII", image, payload)
                    region = address_sites[payload]
                    rows, local_pitch, bus_pitch = 1, 0, 0
                    if opcode == 0x21:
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

    def audit_group(self, programs, output_region, output_offset, output_bytes, *, inputs=None, shared=None, extra_outputs=()):
        if not programs or any(not 0 <= core < self.target.cores for core in programs):
            raise ValueError("invalid group members")
        end = output_offset + output_bytes
        beat = self.target.dma_beat
        if (output_offset < 0 or output_bytes <= 0 or output_offset % beat or output_bytes % beat
                or end > len(self.regions[output_region])):
            raise ValueError("invalid group output range")
        outputs = [(output_region, output_offset, end), *extra_outputs]
        writes = [[] for _ in outputs]
        members = self.group_members(programs, shared)
        for core, decoded in members.items():
            streams, copies = decoded.streams, decoded.copies
            for stream in (0, 3):
                for opcode, payload in streams[stream]:
                    if opcode not in (0x20, 0x21):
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
        for (_, cursor, end), entries in zip(outputs, writes, strict=True):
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
                    shared_access |= opcode in (0x11, 0x19)
                    if opcode == 0x19 and owners.setdefault(payload, (member, stream)) != (member, stream):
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
        m, n, block = self.target.mxu_shape
        a_beat, b_beat, c_read_beat, c_write_beat = self.target.mxu_beats
        spad = None if decoded.shared else np.full(self.target.spad_bytes // 2, np.nan, dtype="<f2")
        raw = self.shared_spm if decoded.shared else memoryview(spad).cast("B")
        order = list(range(4))
        if sync is not None:
            rng.shuffle(order)
        dma_delays = {}
        config = [0] * 5
        accum = None
        regs = {}
        pcs = [0] * 4
        counters = [[0] * 8 for _ in streams]
        ai, bi = np.arange(m)[:, None], np.arange(n)[:, None]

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
                if opcode == 0x10:
                    producer, counter, target = payload & 0xffff, (payload >> 16) & 255, payload >> 24
                    current = counters[producer][counter]
                    if current < target:
                        stalls.append(f"{member}/{stream} PC {address:#x} local {producer}:{counter} {current}/{target}")
                        continue
                    if sync is not None and target:
                        sync.wait(flow, sync.local[member, producer, counter][target - 1])
                elif opcode == 0x18:
                    counters[stream][payload] += 1
                    if sync is not None:
                        sync.publish(flow, sync.local.setdefault((member, stream, payload), []))
                elif opcode in (0x11, 0x19):
                    event = payload & 0xffff
                    if sync is None:
                        raise ValueError(f"event {event} at PC {address:#x} requires a group producer")
                    releases = sync.events[event]
                    if opcode == 0x19:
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
                elif opcode in (0x20, 0x21):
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
                elif opcode == 0x41:
                    index, value = payload & 255, payload >> 8
                    if index >= 5 or (index == 0 and value != 1) or (index and value % 2) or value >= 1 << 32:
                        raise ValueError("invalid MXU stride configuration")
                    config[index] = value
                elif opcode == 0x30:
                    base = payload & 0xfffff
                    if payload >> 20 != 1:
                        raise ValueError("only broadcast MXU_LOAD_C is supported")
                    span(base, n * 2, c_read_beat, c_read_beat)
                    accum = np.tile(spad[base // 2:base // 2 + n].astype(np.float32), (m, 1))
                elif opcode == 0x40:
                    a, b, k = payload & 0xfffff, (payload >> 20) & 0xfffff, payload >> 40
                    _, am, ak, bn, bk = config
                    if not k or accum is None or config[0] != 1:
                        raise ValueError("invalid MXU_EXEC state")
                    span(a, (m - 1) * am + (k - 1) * ak + 2, a_beat, 2)
                    span(b, (n - 1) * bn + (k - 1) * bk + 2, b_beat, 2)
                    ki = np.arange(k)
                    av = spad[a // 2 + ai * (am // 2) + ki * (ak // 2)].astype(np.float32)
                    bv = spad[b // 2 + bi * (bn // 2) + ki * (bk // 2)].astype(np.float32)
                    products = av[:, None, :] * bv[None, :, :]
                    complete = k // block * block
                    sums = products[..., :complete:4] + products[..., 1:complete:4]
                    sums += products[..., 2:complete:4] + products[..., 3:complete:4]
                    if complete < k:
                        tail = products[..., complete]
                        if k - complete >= 2:
                            tail = tail + products[..., complete + 1]
                        if k - complete == 3:
                            tail = tail + products[..., complete + 2]
                        sums = np.concatenate((sums, tail[..., None]), axis=2)
                    accum = np.add.accumulate(np.concatenate((accum[..., None], sums), axis=2), axis=2)[..., -1]
                elif opcode == 0x50:
                    base, stride = payload & 0xfffff, payload >> 22
                    if (payload >> 20) & 3 != 1 or stride < 2 * n or stride % 2 or accum is None:
                        raise ValueError("invalid MXU_STORE_C")
                    span(base, (m - 1) * stride + 2 * n, c_write_beat, 2)
                    for row in range(m):
                        start = (base + row * stride) // 2
                        spad[start:start + n] = accum[row]
                else:
                    dst, vl, upper = payload & 63, (payload >> 6) & 0xffff, payload >> 24
                    fmt = (payload >> 22) & 3
                    dtype = np.dtype("<f4" if fmt == 1 else "<f2")
                    value_bytes = dtype.itemsize
                    if (fmt > 1 or dst >= self.target.vpu_regs
                            or not 0 < vl <= self.target.vpu_reg_bytes // value_bytes):
                        raise ValueError("invalid VPU operand")
                    if opcode in (0x60, 0x61):
                        beat = self.target.vpu_read_beat if opcode == 0x60 else self.target.vpu_write_beat
                        span(upper, vl * value_bytes, beat, beat)
                        vector = np.frombuffer(raw, dtype=dtype, count=vl, offset=upper)
                        if opcode == 0x60:
                            regs[dst] = vector.copy()
                        else:
                            vector[:] = read_reg(dst, vl, dtype)
                    elif opcode == 0x62:
                        literal = upper.to_bytes(4, "little")
                        if fmt == 0 and upper >> 16:
                            raise ValueError("invalid FP16 literal")
                        regs[dst] = np.full(vl, np.frombuffer(literal, dtype=dtype, count=1)[0], dtype=dtype)
                    elif opcode == 0x63:
                        lhs, src_fmt = upper & 63, upper >> 6
                        if src_fmt not in (0, 1) or src_fmt == fmt or dst == lhs:
                            raise ValueError("invalid VCVT operands")
                        regs[dst] = read_reg(lhs, vl, np.dtype("<f4" if src_fmt else "<f2")).astype(dtype)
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
                        if opcode == 0x68:
                            value = left + right
                        elif opcode == 0x6A:
                            value = left * right
                        else:
                            value = (np.maximum if opcode == 0x6C else np.minimum)(left, right)
                            mixed_zeros = (left == 0) & (right == 0) & (np.signbit(left) != np.signbit(right))
                            value[mixed_zeros] = 0.0 if opcode == 0x6C else -0.0
                        regs[dst] = value
                pcs[stream] += 1
                advanced = True
            if not pending:
                return
            yield advanced, stalls
