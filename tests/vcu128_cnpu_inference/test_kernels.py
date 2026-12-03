"""Execute small generated programs in the offline instruction interpreter."""
from array import array
from io import BytesIO
import json
from pathlib import Path
import struct
import unittest

from kernels import (Buffer, INPUT, OUTPUT, SPAD, WEIGHTS, WORK, ZERO,
                     Program, halfwords, pointwise, spatial_conv)
from test_resnet50 import entries, flat_half, run_reference


def half(data):
    return [x for x, in struct.iter_unpack("<e", data)]


def pack_points(points, pitch):
    return flat_half(value for first in range(0, len(points), 4)
                     for channel in range(0, pitch, 4)
                     for row in points[first:first + 4]
                     for value in row[channel:channel + 4])


def run(program, weights, inputs, dst, work=b""):
    memory = {WEIGHTS: weights.getvalue(), ZERO: bytes(SPAD), INPUT: inputs,
              OUTPUT: bytearray(dst.size), WORK: bytearray(work)}
    return half(run_reference(program, memory))


class InferenceKernels(unittest.TestCase):
    def test_dense_pointwise_and_running_max(self):
        src = Buffer(36, 8, INPUT, packed=True)
        points = [[(r + 3 * c) % 9 - 4 for c in range(8)] for r in range(src.rows)]
        weights = [(i % 7) - 3 for i in range(40 * 8)]
        bias = [i % 9 - 7 for i in range(40)]
        expected = [[max(0, sum(x * w for x, w in zip(point, weights[i*8:(i+1)*8])) + bias[i])
                     for i in range(40)] for point in points]
        for pool in (False, True):
            dst = Buffer(1 if pool else src.rows, 40, OUTPUT, packed=not pool)
            p, params = Program(), BytesIO()
            pointwise(p, params, src, dst, halfwords(flat_half(weights)), halfwords(flat_half(bias)), relu=True, pool=pool)
            actual = run(p, params, pack_points(points, 8), dst)
            want = list(map(max, zip(*expected))) if pool else half(pack_points(expected, 40))
            self.assertEqual(actual, want)

    def test_dynamic_transform_orientation(self):
        for c in (3, 64):
            src, dst = (Buffer(4, c, region, packed=True) for region in (INPUT, OUTPUT))
            transform = Buffer(1, c*c, WORK)
            matrix = [(i * 3 + i // c) % 7 - 3 for i in range(c*c)]
            width = src.pitch // 2
            data = [[(r + k) % 5 - 2 for k in range(c)] + [0]*(width-c) for r in range(4)]
            p, params = Program(), BytesIO()
            pointwise(p, params, src, dst, None, None, transform=transform)
            result = [[sum(x*w for x, w in zip(row, matrix[j*c:j*c+c]))
                       for j in range(c)] + [0]*(width-c) for row in data]
            mat = flat_half(matrix + [0]*(transform.pitch//2-c*c))
            self.assertEqual(run(p, params, pack_points(data, width), dst, mat),
                             half(pack_points(result, width)))

    def test_spatial_kernels_border_stride_and_clamp(self):
        h, w = 5, 7
        for depthwise, stride in ((False, 2), (True, 1), (True, 2)):
            for channels in ((8, 16) if depthwise else (3,)):
                oh, ow = (h + stride - 1)//stride, (w + stride - 1)//stride
                outputs = channels if depthwise else 8
                src, dst = Buffer(h*w, channels, INPUT), Buffer(oh*ow, outputs, OUTPUT)
                inputs = [[(p + 3*c) % 7 - 3 if c < channels else 0
                           for c in range(src.pitch//2)] for p in range(h*w)]
                kernel_channels = 1 if depthwise else 3
                weights = [i%5-2 for i in range(outputs*kernel_channels*9)]
                bias = [i % 4 - 2 for i in range(outputs)]
                expected = []
                for y in range(oh):
                    for x in range(ow):
                        for c in range(outputs):
                            total = bias[c]
                            for ky in range(3):
                                for kx in range(3):
                                    iy, ix = y*stride+ky-1, x*stride+kx-1
                                    if 0 <= iy < h and 0 <= ix < w:
                                        for ci in range(kernel_channels):
                                            total += (inputs[iy*w+ix][c if depthwise else ci] *
                                                      weights[(c*kernel_channels+ci)*9+ky*3+kx])
                            expected.append(min(6, max(0, total)))
                p, params = Program(), BytesIO()
                spatial_conv(p, params, src, dst, (h,w), (oh,ow), stride, halfwords(flat_half(weights)), halfwords(flat_half(bias)), depthwise)
                self.assertEqual(run(p, params, flat_half(sum(inputs, [])), dst), expected)

    def test_pointwise_residual_with_partial_tile(self):
        src = Buffer(5, 8, INPUT)
        dst = Buffer(5, 40, OUTPUT)
        skip = Buffer(5, 40, WORK)
        p, params = Program(), BytesIO()
        pointwise(p, params, src, dst, halfwords(flat_half([1]*320)), [0]*40, residual=skip)
        values = list(range(-100, 100))
        self.assertEqual(run(p, params, flat_half([1]*40), dst, flat_half(values)),
                         [8 + i for i in values])


class BundleChecks(unittest.TestCase):
    def test_dma_spans_and_relocations(self):
        tests = Path(__file__).resolve().parents[1]
        for model in ("pointnet", "mobilenet_v2"):
            bundle = tests / f"vcu128_cnpu_{model}" / "build"
            if not (bundle / "model.json").is_file():
                continue
            metadata = json.loads((bundle / "model.json").read_text())
            limits = [(bundle / "weights.bin").stat().st_size, SPAD, metadata["input_bytes"],
                      metadata["logits_bytes"], metadata["work_bytes"]]
            relocations = array("I")
            relocations.frombytes((bundle / "relocations.bin").read_bytes())
            with (bundle / "programs.bin").open("rb") as stream:
                for op in metadata["operations"]:
                    with self.subTest(model=model, layer=op["name"]):
                        stream.seek(op["offset"])
                        image = stream.read(op["bytes"])
                        directory = entries(image)
                        descriptors = max(base + length for _, _, base, length, _ in directory)
                        seen = set()
                        for kind, _, base, length, _ in directory:
                            for insn, in struct.iter_unpack("<Q", image[base:base + length]):
                                opcode, offset = insn & 255, insn >> 8
                                if not 0x20 <= opcode <= 0x24:
                                    continue
                                self.assertIn(kind, (1, 4))
                                seen.add(offset)
                                self.assertGreaterEqual(offset, descriptors)
                                token, local, length_bytes = struct.unpack_from("<QII", image, offset)
                                region, bus = token >> 56, token & ((1 << 56) - 1)
                                self.assertEqual((bus | local | length_bytes) % 16, 0)
                                self.assertGreater(length_bytes, 0)
                                self.assertIn(region, (WORK, OUTPUT) if kind == 4 else
                                              (WEIGHTS, ZERO, INPUT, WORK))
                                local_end, bus_end = local + length_bytes, bus + length_bytes
                                for i in range(opcode - 0x20):
                                    count, ss, bs = struct.unpack_from("<HHI", image, offset + 16 + 8*i)
                                    self.assertGreater(count, 0)
                                    local_end += 16 * (count-1) * ss
                                    bus_end += 16 * (count-1) * bs
                                self.assertLessEqual(local_end, SPAD)
                                self.assertLessEqual(bus_end, limits[region])
                        start = op["relocation"]
                        self.assertEqual(seen, set(relocations[start:start + op["relocations"]]))


if __name__ == "__main__":
    unittest.main()
