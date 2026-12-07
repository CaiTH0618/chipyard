"""VCU128 inference kernels using the existing CNPU instruction encoder."""
from array import array
from dataclasses import dataclass
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vcu128_cnpu_resnet50"))
from build_assets import align, halfwords, little_endian
from compile_model import (INPUT, LD, MXU, OUTPUT, SPAD, ST, VPU, WEIGHTS,
                           ZERO, WORK, VLD, VST, VADD, VMIN, VMAX, Program, transfer, vector, word)


@dataclass(frozen=True)
class Buffer:
    rows: int
    channels: int
    region: int
    offset: int = 0
    packed: bool = False

    @property
    def pitch(self):
        return align(self.channels, 8) * 2

    @property
    def size(self):
        return (align(self.rows, 4) if self.packed else self.rows) * self.pitch


def parameters(directory, layer):
    records = layer["parameters"]
    return tuple(halfwords((directory / records[key]["file"]).read_bytes())
                 for key in ("weight", "bias"))


def cfg(p, mode, a_m=0, a_k=0, b_n=0, b_k=0):
    p.code[MXU].extend(word(0x41, reg | (value << 8))
                       for reg, value in enumerate((mode, a_m, a_k, b_n, b_k)))


def execute(a, b, k):
    return word(0x40, a | (b << 20) | (k << 40))


def init(address):
    return word(0x30, address | (1 << 20))


def store(address, pitch=0):
    return word(0x50, address | ((1 << 20) | (pitch << 22) if pitch else 0))


def epilogue(p, base, rows, width, activation, residual=None, six=None):
    p.post(MXU)
    p.wait(VPU, MXU, p.tiles + 1)
    ops = p.code[VPU]
    for i in range(0, rows * width, 32):
        vl = min(32, rows * width - i)
        addr = base + i * 2
        ops.append(transfer(VLD, 0, vl, addr))
        if residual is not None:
            ops.extend((transfer(VLD, 1, vl, residual + 2 * i), vector(VADD, 0, 0, 1, vl)))
        if activation:
            ops.append(vector(VMAX, 0, 0, 0, vl, rhs_mode=2))
        if six is not None:
            ops.append(vector(VMIN, 0, 0, 2, vl))
        ops.append(transfer(VST, 0, vl, addr))
    p.store(VPU)


def pointwise(p, params, src, dst, weights, biases, *, relu=False,
              clamp=False, pool=False, residual=None, transform=None,
              panel_limit=32, row_tile=32):
    """Retain a weight panel in SPM and reuse each activation tile across it."""
    k = src.channels
    oc = dst.channels
    # C tile, A tile, B panel, bias, and optional residual share the local SPM.
    width = min(panel_limit, align(oc, 8))
    rows = row_tile if src.rows > 1 else 4
    a_bytes = rows * src.pitch
    weight_pitch = align(k, 8) * 2
    b_local = a_bytes
    b_bytes = width * weight_pitch if transform is None else align(oc, 8) * weight_pitch
    bias = b_local + b_bytes
    c_local = bias + width * 4
    residual_local = c_local + rows * width * 2
    const = residual_local + (rows * width * 2 if residual is not None else 0)
    if const + 64 > SPAD:
        raise ValueError("pointwise tile exceeds SPM")

    # Packed A is directly consumable by Dense MXU. Dynamic B uses each
    # transform row as one B column, with four K elements per EXEC.
    dense = src.packed and transform is None
    cfg(p, 0 if dense else 1, 8 if src.packed else src.pitch, 2,
        k * 2 if transform is not None else weight_pitch, 2)

    six = None
    if clamp:
        six = params.tell()
        params.write(struct.pack("<32e", *([6.0] * 32)))

    for col in range(0, oc, width):
        panel = min(width, align(oc - col, 8))
        panel_bytes = panel * 2
        packed = array("H", [0]) * (b_bytes // 2)
        packed_bias = array("H", [0]) * (width * 2)
        if transform is None:
            for lane in range(min(panel, oc - col)):
                for j in range(k):
                    offset = (lane // 4 * weight_pitch * 2 + j // 4 * 16 +
                              lane % 4 * 4 + j % 4) if dense else lane * (weight_pitch // 2) + j
                    packed[offset] = weights[(col + lane) * k + j]
                packed_bias[(lane // 4) * 8 + lane % 4] = biases[col + lane]
        weight_offset = params.tell()
        params.write(little_endian(packed))
        params.write(little_endian(packed_bias))
        for first in range(0, src.rows, rows):
            count = min(rows, src.rows - first)
            p.begin()
            if first == 0:
                if clamp and col == 0:
                    p.dma(LD, WEIGHTS, six, const, 64)
                p.dma(LD, WEIGHTS, weight_offset, b_local, b_bytes + width * 4)
                if transform is not None:
                    p.dma(LD, transform.region, transform.offset, b_local, transform.pitch)
            if count % 4:
                p.dma(LD, ZERO, 0, 0, a_bytes)
            p.dma(LD, src.region, src.offset + first * src.pitch, 0, count * src.pitch)
            if residual is not None:
                p.dma(LD, residual.region, residual.offset + first * residual.pitch + col * 2,
                      residual_local, panel_bytes, ((count, panel_bytes, residual.pitch),))
            ops = p.compute(MXU)
            for row in range(0, count, 4):
                for lane in range(0, panel, 4):
                    ops.append(init(bias + lane * 4))
                    a = row * src.pitch
                    if transform is not None:
                        b = b_local + (col + lane) * k * 2
                        for j in range(0, k, 4):
                            ops.append(execute(a + j * 8, b + j * 2, min(4, k - j)))
                    else:
                        ops.append(execute(a, b_local + lane * weight_pitch, k))
                    if dst.packed:
                        ops.append(store(c_local + row * panel_bytes + lane * 8))
                    else:
                        ops.append(store(c_local + row * panel_bytes + lane * 2, panel_bytes))

            if clamp and col == 0 and first == 0:
                p.wait(VPU, LD, 1)
                p.code[VPU].append(transfer(VLD, 2, 32, const))
            if pool:
                p.post(MXU)
                p.wait(VPU, MXU, p.tiles + 1)
                vpu = p.code[VPU]
                for row in range(count):
                    reg = 0 if first == row == 0 else 1
                    vpu.append(transfer(VLD, reg, panel, c_local + row * panel_bytes))
                    if reg:
                        vpu.append(vector(VMAX, 0, 0, 1, panel))
                if first + count == src.rows:
                    vpu.extend((vector(VMAX, 0, 0, 0, panel, rhs_mode=2), transfer(VST, 0, panel, c_local)))
                p.store(VPU)
                if first + count == src.rows:
                    p.dma(ST, dst.region, dst.offset + col * 2, c_local, panel_bytes)
            else:
                if relu or residual is not None:
                    epilogue(p, c_local, align(count, 4) if dst.packed else count, panel,
                             relu, residual_local if residual is not None else None, six)
                else:
                    p.store(MXU)
                if dst.packed:
                    p.dma(ST, dst.region, dst.offset + first * dst.pitch + col * 8,
                          c_local, panel_bytes * 4, ((align(count, 4) // 4, panel_bytes * 4, dst.pitch * 4),))
                else:
                    p.dma(ST, dst.region, dst.offset + first * dst.pitch + col * 2,
                          c_local, panel_bytes, ((count, panel_bytes, dst.pitch),))
            p.end()


def spatial_conv(p, params, src, dst, hw, out_hw, stride, weights, biases, depthwise):
    """Stage a clipped NHWC halo and run the 3x3 stem or diagonal depthwise."""
    height, width = hw
    out_height, out_width = out_hw
    positions = 32
    halo_width = (positions - 1) * stride + 3
    row_bytes = halo_width * 16
    weights_bytes = 9 * 8 * 16
    a_local = weights_bytes + 32
    c_local = a_local + 3 * row_bytes
    const = c_local + positions * 16
    six = params.tell()
    params.write(struct.pack("<32e", *([6.0] * 32)))
    cfg(p, 1, stride * 16, 2, 16 if depthwise else 48, 2)
    for col in range(0, dst.channels, 8):
        packed = array("H", [0]) * (weights_bytes // 2)
        bias = array("H", [0]) * 16
        for lane in range(8):
            oc = col + lane
            bias[(lane // 4) * 8 + lane % 4] = biases[oc]
            for tap in range(9):
                if depthwise:
                    packed[tap * 64 + lane * 8 + lane] = weights[oc * 9 + tap]
                else:
                    for ic in range(3):
                        packed[tap // 3 * 192 + lane * 24 + tap % 3 * 8 + ic] = weights[(oc * 3 + ic) * 9 + tap]
        offset = params.tell()
        params.write(little_endian(packed))
        params.write(little_endian(bias))
        for y in range(out_height):
            for x in range(0, out_width, positions):
                count = min(positions, out_width - x)
                p.begin()
                if x == y == 0:
                    p.dma(LD, WEIGHTS, offset, 0, weights_bytes + 32)
                    if col == 0:
                        p.dma(LD, WEIGHTS, six, const, 64)
                x0, y0 = x * stride - 1, y * stride - 1
                used = (align(count, 4) - 1) * stride + 3
                left, right = max(0, x0), min(width, x0 + used)
                top, bottom = max(0, y0), min(height, y0 + 3)
                if (left, right, top, bottom) != (x0, x0 + used, y0, y0 + 3):
                    p.dma(LD, ZERO, 0, a_local, 3 * row_bytes)
                p.dma(LD, src.region, src.offset + (top * width + left) * src.pitch +
                      (col * 2 if depthwise else 0),
                      a_local + (top - y0) * row_bytes + (left - x0) * 16, 16,
                      ((right - left, 16, src.pitch), (bottom - top, row_bytes, width * src.pitch)))
                ops = p.compute(MXU)
                for px in range(0, count, 4):
                    for lane in (0, 4):
                        ops.append(init(weights_bytes + lane * 4))
                        for ky in range(3):
                            a = a_local + ky * row_bytes + px * stride * 16
                            if depthwise:
                                for kx in range(3):
                                    b = (ky * 3 + kx) * 128 + lane * 18
                                    ops.append(execute(a + kx * 16 + lane * 2, b, 4))
                            else:
                                ops.append(execute(a, ky * 384 + lane * 48, 24))
                        ops.append(store(c_local + px * 16 + lane * 2, 16))
                if col == x == y == 0:
                    p.wait(VPU, LD, 1)
                    p.code[VPU].append(transfer(VLD, 2, 32, const))
                epilogue(p, c_local, count, 8, True, six=const)
                p.dma(ST, dst.region, dst.offset + (y * out_width + x) * dst.pitch + col * 2,
                      c_local, 16, ((count, 16, dst.pitch),))
                p.end()
