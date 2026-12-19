"""Shared MXU configuration and private Scratchpad validation."""
from dataclasses import dataclass

from .contract import VALUES
from .target import align


def write_config(config, index, value):
    if (not VALUES["MXU_CFG_FIRST"] <= index <= VALUES["MXU_CFG_LAST"]
            or not 0 <= value < 1 << 32 or index <= 4 and value % 2):
        raise ValueError("invalid MXU configuration")
    config[index] = value


@dataclass(frozen=True)
class Run:
    a: int
    b: int
    c: int
    rows: int
    cols: int
    k: int
    a_m: int
    a_k: int
    b_n: int
    b_k: int
    c_pitch: int
    group_pitch: int
    initial: int
    initial_pitch: int
    initial_mode: int
    output_bytes: int
    packed: bool
    end: int
    geometry: int
    halo: tuple
    pixel_pitch: int


def decode_run(target, cfg, payload):
    shaped = target.shaped
    if not 0 <= payload < (3 << 54 if shaped else 1 << 54):
        raise ValueError("invalid MXU_RUN opcode or reserved bits")
    _, am, ak, bn, bk, shape, k, cp, mode, initial, ip, gp = cfg[:12]
    geometry = mode >> 6
    offsets = tuple(x - (1 << 32) if x >> 31 else x for x in cfg[12:14])
    halo = ()
    pixel = 0
    rows, cols = shape & 65535, shape >> 16
    init, reuse = mode >> 1 & 3, mode >> 4 & 3
    packed = bool(mode & 1)
    width = 4 if mode & 8 else 2
    a, b, c = ((payload >> shift & 0x3ffff) * 2 for shift in (0, 18, 36))
    ab, bb, ir, cw = target.mxu_beats
    if (min(rows, cols, k) <= 0 or k > 65535 or geometry > 2 or init == 3 or reuse == 3
            or max(cfg) >= 1 << 32 or min(cfg) < 0 or any(s % 2 for s in (am, ak, bn, bk))
            or cp < cols * width or (cp | c) % width
            or packed and (b % bb or gp % bb or gp < align(k, 4) * 16)
            or init == 1 and initial % 2
            or init == 2 and ((initial | ip) % 4 or ip < cols * 4)):
        raise ValueError("invalid MXU_RUN configuration")
    if shaped:
        a_bytes, b_bytes = align(rows * 2, 64), align(cols * 2, 64)
        if (geometry or packed or am != 2 or bn != 2 or (a | b | ak | bk) % 64
                or ak < a_bytes or bk < b_bytes):
            raise ValueError("invalid shaped operand layout")
        a_spans = [(a, a + (k - 1) * ak + a_bytes)]
        b_end = b + (k - 1) * bk + b_bytes
    elif geometry:
        pixel = cfg[14]
        halo = (a, a + offsets[0], a + offsets[1])
        dw = geometry == 2
        if (not packed or pixel != ab or am not in (pixel, 2 * pixel) or ak != 2
                or any(x < 0 or x % ab for x in halo)
                or (dw and (k != 1 or cols > 16 or reuse))
                or (not dw and (k % 4 or k > pixel // 2))
                or gp < (align(9 * 16, bb) if dw else 9 * k * 16)):
            raise ValueError("invalid spatial MXU_RUN configuration")
        a_spans = [(x, x + (rows - 1) * am + 3 * pixel) for x in halo]
        b_end = b + (cols - 1) // 8 * gp + (align(9 * 16, bb) if dw else 9 * k * 16)
    else:
        a_spans = [(a, align(a + (rows - 1) * am + (k - 1) * ak + 2, ab))]
        b_end = align(b + (cols - 1) // 8 * gp + (k - 1) * 16 + 16 if packed else
                      b + (cols - 1) * bn + (k - 1) * bk + 2, bb)
    c_end = c + (rows - 1) * cp + cols * width
    init_end = (align(initial + cols * 2, ir) if init == 1 else
                align(initial + (rows - 1) * ip + cols * 4, ir) if init == 2 else 0)

    def overlaps(start, end, beat):
        return start // beat * beat < (align(c_end, cw) if shaped else c_end) and (c // cw * cw if shaped else c) < end

    inplace = init == 2 and width == 4 and initial == c and ip == cp
    end = max(*(end for _, end in a_spans), b_end, align(c_end, cw), init_end)
    if (end > target.spad_bytes or any(overlaps(start, end, ab) for start, end in a_spans) or overlaps(b, b_end, bb)
            or init and not inplace and overlaps(initial, init_end, ir)):
        raise ValueError("MXU_RUN Scratchpad range or alias violation")
    return Run(a, b, c, rows, cols, k, am, ak, bn, bk, cp, gp, initial, ip, init,
               width, packed, end, geometry, halo, pixel)
