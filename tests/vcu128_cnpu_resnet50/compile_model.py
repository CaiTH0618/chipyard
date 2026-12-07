"""Compile the exported inference graph for the 4x4x4 / 128 KiB CNPU."""
from array import array
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import struct
import sys

from build_assets import align, manifest, packed_parameters

BEAT = 16
SPAD = 128 * 1024
WEIGHTS, ZERO, INPUT, OUTPUT, WORK = range(5)
LD, MXU, VPU, ST = range(4)


def word(opcode, payload=0):
    if not 0 <= payload < 1 << 56:
        raise ValueError("instruction payload overflow")
    return opcode | (payload << 8)


VLD, VST, VFILL, VCVT = range(0x60, 0x64)
VADD, VSUB, VMUL, VMIN, VMAX = range(0x68, 0x6d)


def vpu_word(op, reg, vl, upper, wide=False):
    return word(op, reg | (vl << 6) | (int(wide) << 22) | (upper << 24))


def vector(op, vd, vs1, vs2, vl, *, wide=False, widen_rhs=False, rhs_mode=0):
    operands = vs1 | (vs2 << 6) | (int(widen_rhs) << 13) | (rhs_mode << 14)
    return vpu_word(op, vd, vl, operands, wide)


def transfer(op, reg, vl, offset):
    if offset % BEAT or offset + vl * 2 > SPAD or not 0 < vl <= 64:
        raise ValueError("invalid FP16 vector transfer")
    return vpu_word(op, reg, vl, offset)


@dataclass(frozen=True)
class Tensor:
    h: int
    w: int
    c: int
    region: int
    offset: int = 0

    @property
    def pixel(self):
        return align(self.c, 8) * 2

    @property
    def size(self):
        return self.h * self.w * self.pixel

    def at(self, y, x, c=0):
        if not (0 <= y < self.h and 0 <= x < self.w and 0 <= c < self.pixel // 2):
            raise ValueError("tensor coordinate outside its allocation")
        return self.offset + (y * self.w + x) * self.pixel + 2 * c


class Program:
    def __init__(self):
        self.code = [array("Q") for _ in range(4)]
        self.descriptors = bytearray()
        self.relocations = array("I")
        self.tiles = 0
        self.tile_map = [array("I") for _ in range(4)]

    def wait(self, stream, producer, count):
        self.code[stream].append(word(0x10, producer | (count << 24)))

    def post(self, stream):
        self.code[stream].append(word(0x18))

    def begin(self):
        for markers, stream in zip(self.tile_map, self.code):
            markers.append(len(stream) * 8)
        if self.tiles:
            self.wait(LD, ST, self.tiles)

    def compute(self, engine):
        self.post(LD)
        self.wait(engine, LD, self.tiles + 1)
        return self.code[engine]

    def store(self, engine):
        self.post(engine)
        self.wait(ST, engine, self.tiles + 1)

    def end(self):
        self.post(ST)
        self.tiles += 1

    def dma(self, stream, region, bus, local, length, dims=()):
        if (
            bus < 0 or local < 0 or length <= 0 or
            any(x % BEAT for x in (bus, local, length)) or
            local + length + sum((n - 1) * ss for n, ss, _ in dims) > SPAD or
            region == ZERO and bus + length > SPAD
        ):
            raise ValueError("invalid DMA span or alignment")
        offset = len(self.descriptors)
        self.relocations.append(offset)
        self.code[stream].append(word(0x20 + len(dims), offset))
        self.descriptors.extend(struct.pack("<QII", (region << 56) | bus, local, length))
        for count, local_step, bus_step in dims:
            if not (0 < count < 65536 and local_step >= length and bus_step >= length
                    and local_step % BEAT == bus_step % BEAT == 0):
                raise ValueError("invalid DMA dimension")
            self.descriptors.extend(struct.pack("<HHI", count, local_step // BEAT, bus_step // BEAT))

    def seal(self):
        for stream in self.code:
            if not stream:
                stream.append(word(0x18, 7))
        starts = [80]
        for stream in self.code:
            starts.append(starts[-1] + len(stream) * 8)
        image = bytearray(struct.pack("<4sHHII", b"CNPU", 2, 4, 16, 0))
        for kind, (start, end) in enumerate(zip(starts, starts[1:]), 1):
            image.extend(struct.pack("<HHIII", kind, 0, start, end - start, 0))
        for stream in self.code:
            for i, instruction in enumerate(stream):
                if 0x20 <= instruction & 0xff <= 0x24:
                    stream[i] = instruction + (starts[-1] << 8)
            image.extend(stream.tobytes())
        image.extend(self.descriptors)
        relocations = array("I", (starts[-1] + p for p in self.relocations))
        tile_map = [array("I", (start + pc for pc in markers))
                    for start, markers in zip(starts, self.tile_map)]
        return image, relocations, tile_map


def pair(value):
    return (value, value) if isinstance(value, int) else tuple(value)


def conv(program, src, dst, kernel, stride, padding, weights):
    kh, kw = kernel
    sy, sx = stride
    py, px = padding
    b_size = kh * kw * src.pixel * 8
    a_start = b_size + 32
    width = align(dst.w, 4)
    width = min(width, 32)
    while a_start + kh * ((width - 1) * sx + kw) * src.pixel + width * 16 > SPAD:
        width -= 4
        if width == 0:
            raise ValueError("minimal convolution tile exceeds SPM")
    a_width = (width - 1) * sx + kw
    a_row = a_width * src.pixel
    c_start = a_start + kh * a_row
    for register, value in enumerate((1, sx * src.pixel, 2, 2, 16)):
        program.code[MXU].append(word(0x41, register | (value << 8)))
    for oc, (weight, bias) in enumerate(weights):
        first = True
        for y in range(dst.h):
            for x in range(0, dst.w, width):
                program.begin()
                if first:
                    program.dma(LD, WEIGHTS, weight, 0, b_size)
                    program.dma(LD, WEIGHTS, bias, b_size, 32)
                    first = False
                count = min(width, dst.w - x)
                x0, y0 = x * sx - px, y * sy - py
                used_width = (align(count, 4) - 1) * sx + kw
                left, right = max(0, x0), min(src.w, x0 + used_width)
                top, bottom = max(0, y0), min(src.h, y0 + kh)
                if (left, top, right, bottom) != (x0, y0, x0 + used_width, y0 + kh):
                    program.dma(LD, ZERO, 0, a_start, kh * a_row)
                if left < right and top < bottom:
                    local = a_start + (top - y0) * a_row + (left - x0) * src.pixel
                    program.dma(LD, src.region, src.at(top, left), local, (right - left) * src.pixel,
                                ((bottom - top, a_row, src.w * src.pixel),))
                stream = program.compute(MXU)
                for ox in range(0, count, 4):
                    for lane in range(0, 8, 4):
                        stream.append(word(0x30, (1 << 20) | (b_size + lane * 4)))
                        for tap in range(kh):
                            a = a_start + ox * sx * src.pixel + tap * a_row
                            b = tap * kw * src.pixel * 8 + lane * 2
                            stream.append(word(0x40, a | (b << 20) | ((kw * src.pixel // 2) << 40)))
                        c = c_start + ox * 16 + lane * 2
                        stream.append(word(0x50, c | (1 << 20) | (16 << 22)))
                program.store(MXU)
                program.dma(ST, dst.region, dst.at(y, x, oc * 8), c_start, 16,
                            ((count, 16, dst.pixel),))
                program.end()


def elementwise(program, inputs, dst, op):
    chunk = 8192
    for base in range(0, dst.size, chunk):
        size = min(chunk, dst.size - base)
        program.begin()
        for index, src in enumerate(inputs):
            program.dma(LD, src.region, src.offset + base, index * chunk, size)
        stream = program.compute(VPU)
        for offset in range(0, size, 64):
            vl = min(32, (size - offset) // 2)
            stream.append(transfer(VLD, 0, vl, offset))
            if op == VADD:
                stream.append(transfer(VLD, 1, vl, offset + chunk))
            stream.append(vector(op, 0, 0, int(op == VADD), vl, rhs_mode=2 if op == VMAX else 0))
            stream.append(transfer(VST, 0, vl, offset))
        program.store(VPU)
        program.dma(ST, dst.region, dst.offset + base, 0, size)
        program.end()


def maxpool(program, src, dst, kernel, stride, padding):
    kh, kw = kernel
    sy, sx = stride
    py, px = padding
    for y in range(dst.h):
        for x in range(dst.w):
            y0, x0 = y * sy - py, x * sx - px
            top, left = max(0, y0), max(0, x0)
            rows = min(src.h, y0 + kh) - top
            cols = min(src.w, x0 + kw) - left
            if min(rows, cols) <= 0:
                raise ValueError("empty MaxPool window")
            program.begin()
            program.dma(LD, src.region, src.at(top, left), 0, cols * src.pixel,
                        ((rows, cols * src.pixel, src.w * src.pixel),))
            stream = program.compute(VPU)
            size = rows * cols * src.pixel
            for channel in range(0, src.pixel, 64):
                vl = min(32, (src.pixel - channel) // 2)
                stream.append(transfer(VLD, 0, vl, channel))
                for pixel in range(src.pixel, size, src.pixel):
                    stream.append(transfer(VLD, 1, vl, pixel + channel))
                    stream.append(vector(VMAX, 0, 0, 1, vl))
                stream.append(transfer(VST, 0, vl, size + channel))
            program.store(VPU)
            program.dma(ST, dst.region, dst.at(y, x), size, dst.pixel)
            program.end()


def avgpool(program, src, dst):
    count = src.h * src.w
    scale, = struct.unpack("<I", struct.pack("<f", 1 / count))
    for channel in range(0, src.pixel, 64):
        size = min(64, src.pixel - channel)
        vl = size // 2
        program.begin()
        program.dma(LD, src.region, src.offset + channel, 0, size, ((count, size, src.pixel),))
        stream = program.compute(VPU)
        stream.append(vpu_word(VFILL, 1, vl, 0, wide=True))
        for pos in range(count):
            stream.append(transfer(VLD, 0, vl, pos * size))
            stream.append(vector(VADD, 1, 1, 0, vl, wide=True, widen_rhs=True))
        stream.append(vpu_word(VFILL, 2, 1, scale, wide=True))
        stream.append(vector(VMUL, 1, 1, 2, vl, wide=True, rhs_mode=1))
        stream.append(vpu_word(VCVT, 0, vl, 1 | (1 << 6)))
        stream.append(transfer(VST, 0, vl, 0))
        program.store(VPU)
        program.dma(ST, dst.region, dst.offset + channel, 0, size)
        program.end()


CHECKPOINTS = ("maxpool", "layer1_2_relu_2", "layer2_3_relu_2",
               "layer3_5_relu_2", "layer4_2_relu_2", "avgpool", "fc")
SLOT = 112 * 112 * 64 * 2


def compile_model(directory, output):
    model = manifest(directory)
    if sys.byteorder != "little":
        raise ValueError("the program compiler requires a little-endian host")
    if model["forward_order"] != [layer["name"] for layer in model["layers"]]:
        raise ValueError("inconsistent graph order")
    output.mkdir(parents=True, exist_ok=True)
    uses = Counter(name for layer in model["layers"] for name in layer["inputs"])
    tensors = {model["graph_input"]: Tensor(224, 224, 3, INPUT)}
    live_slots = set()
    depth = 0
    operations = []
    checkpoints = []
    with (
        (output / "weights.bin").open("wb") as parameters,
        (output / "programs.bin").open("wb") as programs,
        (output / "relocations.bin").open("wb") as relocations,
        (output / "tile_pc.bin").open("wb") as tile_pcs
    ):
        for layer in model["layers"]:
            name, kind = layer["name"], layer["type"]
            args = [tensors[key] for key in layer["inputs"]]
            src = args[0]
            if kind == "flatten":
                if (src.h, src.w, layer["start_dim"], layer["end_dim"]) != (1, 1, 1, -1):
                    raise ValueError("unsupported flatten")
                # The next consumer inherits the underlying tensor's reference.
                tensors[name] = src
                uses[layer["inputs"][0]] -= 1
                continue
            h, w, c = src.h, src.w, src.c
            if kind in ("conv2d", "max_pool2d"):
                kernel, stride, padding = (pair(layer[field]) for field in
                                           ("kernel_size", "stride", "padding"))
                if pair(layer["dilation"]) != (1, 1):
                    raise ValueError("unsupported dilation")
                h, w = ((n + 2 * p - k) // s + 1 for n, p, k, s in
                        zip((h, w), padding, kernel, stride))
                c = layer.get("out_channels", c)
            elif kind == "adaptive_avg_pool2d":
                if pair(layer["output_size"]) != (1, 1):
                    raise ValueError("unsupported average pooling")
                h = w = 1
            elif kind == "linear":
                if (h, w, src.c) != (1, 1, layer["in_features"]):
                    raise ValueError("invalid FC input")
                c = layer["out_features"]
                kernel, stride, padding = (1, 1), (1, 1), (0, 0)
            elif kind not in ("relu", "add"):
                raise ValueError(f"unsupported operator: {kind}")
            slot = next(i for i in range(depth + 1) if i not in live_slots)
            dst = Tensor(h, w, c, OUTPUT) if name == model["graph_output"] else Tensor(h, w, c, WORK, slot * SLOT)
            if min(h, w, c) <= 0 or dst.size > SLOT or c % 8:
                raise ValueError(f"{name}: unsupported output shape")
            if dst.region == WORK:
                live_slots.add(slot)
                depth = max(depth, slot + 1)
            program = Program()
            if kind in ("conv2d", "linear"):
                if kind == "conv2d" and (layer["groups"] != 1 or layer["in_channels"] != src.c or
                                          layer["padding_mode"] != "zeros"):
                    raise ValueError("unsupported convolution")
                weights = []
                for packed, bias in packed_parameters(directory, layer, *kernel, src.c, c):
                    start = parameters.tell()
                    parameters.write(packed)
                    parameters.write(bias[:8] + bytes(8) + bias[8:] + bytes(8))
                    weights.append((start, start + len(packed)))
                conv(program, src, dst, kernel, stride, padding, weights)
            elif kind == "max_pool2d":
                if layer["ceil_mode"]:
                    raise ValueError("unsupported MaxPool ceil mode")
                maxpool(program, src, dst, kernel, stride, padding)
            elif kind == "adaptive_avg_pool2d":
                avgpool(program, src, dst)
            else:
                if any((a.h, a.w, a.c) != (h, w, c) for a in args):
                    raise ValueError("unsupported add broadcasting")
                elementwise(program, args, dst, VADD if kind == "add" else VMAX)
            image, relocs, pc_map = program.seal()
            info = {"name": name, "kind": kind, "offset": programs.tell(), "bytes": len(image),
                    "relocation": relocations.tell() // 4, "relocations": len(relocs),
                    "tiles": program.tiles, "pc_map": tile_pcs.tell()}
            programs.write(image)
            relocations.write(relocs.tobytes())
            for markers in pc_map:
                tile_pcs.write(markers.tobytes())
            if name in CHECKPOINTS:
                index = len(checkpoints)
                checkpoints.append({"name": name, "shape": [h, w, c], "bytes": dst.size})
                info.update(checkpoint=index, tensor_offset=dst.offset,
                            tensor_bytes=0 if dst.region == OUTPUT else dst.size)
            operations.append(info)
            tensors[name] = dst
            for key in layer["inputs"]:
                uses[key] -= 1
                freed = tensors[key]
                if uses[key] == 0 and freed.region == WORK:
                    live_slots.discard(freed.offset // SLOT)
        code_bytes = programs.tell()
    if [c["name"] for c in checkpoints] != list(CHECKPOINTS):
        raise ValueError("graph checkpoints do not match the supported model")
    if [op["name"] for op in (operations[0], operations[-1])] != ["conv1", model["graph_output"]]:
        raise ValueError("external DMA bindings must belong to the stem and classifier")
    debug_bytes = sum(c["bytes"] for c in checkpoints if c["name"] != "fc")
    metadata = {"model": model["architecture"], "dataset_samples": model["num_samples"],
                "dataset": str(directory.resolve()), "files": model["files"], "operations": operations,
                "input_bytes": tensors[model["graph_input"]].size, "logits_bytes": 2000,
                "debug_bytes": debug_bytes, "checkpoints": checkpoints, "work_bytes": depth * SLOT,
                "baseline_top1": model["reference_accuracy"], "baseline_top5": model["reference_top5_accuracy"]}
    (output / "model.json").write_text(json.dumps(metadata, indent=2) + "\n")
    definitions = {"OP_COUNT": len(operations), "PROGRAM_BYTES": code_bytes, "WORK_BYTES": depth * SLOT,
                   "INPUT_BYTES": metadata["input_bytes"], "LOGITS_BYTES": 2000,
                   "DATASET_SAMPLES": model["num_samples"], "DEBUG_BYTES": debug_bytes}
    fields = ("offset", "bytes", "relocation", "relocations", "tensor_offset", "tensor_bytes")
    entries = "".join("    {" + ", ".join(str(op.get(f, 0)) for f in fields) + "},\n"
                      for op in operations)
    (output / "assets.h").write_text("".join(f"#define {k} {v}u\n" for k, v in definitions.items()) +
                                     "static const struct operation operations[] = {\n" + entries + "};\n")
    with (output / "assets.S").open("w") as source:
        source.write('.section .rodata.resnet50,"a",@progbits\n')
        for symbol, filename in (("weights", "weights.bin"), ("templates", "programs.bin"),
                                 ("relocations", "relocations.bin")):
            path = (output / filename).resolve()
            source.write(f'.balign 64\n.global {symbol}\n{symbol}:\n.incbin {json.dumps(str(path))}\n')
    print(f"{len(operations)} operations, {code_bytes:,} program bytes, {depth} arena slots per core")


if __name__ == "__main__":
    compile_model(Path(sys.argv[1]), Path(sys.argv[2]))
