"""Read model exports and build CFOS program bundles."""
from contextlib import ExitStack
import json
from math import prod
from pathlib import Path
import sys

from kernels import Buffer, INPUT, OUTPUT, Program, WORK, align


class Bundle:
    def __init__(self, directory, output, name, architecture, input_shape, classes, *, input_geometry=None):
        self.directory = directory
        self.output = output
        self.name = name
        self.magic = {"pointnet": "CNPUPN01", "mobilenet_v2": "CNPUMV21",
                      "vit_b_16": "CNPUVT01"}[name]
        self.model = model = json.loads((directory / "manifest.json").read_text())
        self.layers = model["layers"]
        if (sys.byteorder != "little" or model["format_version"] != 2 or
                model["architecture"] != architecture or model["input_shape"] != input_shape or
                model["output_dim"] != classes or model["binary_format"]["endianness"] != "little" or
                model["forward_order"] != [layer["name"] for layer in self.layers]):
            raise ValueError("unexpected model export")
        self.classes = classes
        records = list(model["files"].values())
        for layer in self.layers:
            records.extend(layer.get("parameters", {}).values())
        for r in records:
            width = {"float16": 2, "int32": 4}[r["dtype"]]
            if (width * prod(r["shape"]) != r["bytes"] or
                    (directory / r["file"]).stat().st_size != r["bytes"]):
                raise ValueError(f"invalid size: {r['file']}")
        rows, channels = input_geometry or (prod(input_shape[1:]), 3)
        self.input = Buffer(rows, channels, INPUT, packed=name == "pointnet")
        self.logits = Buffer(1, classes, OUTPUT)
        self.work_bytes = 0
        self.operations = []
        self.external = []
        self.checkpoints = []

    def __enter__(self):
        self.output.mkdir(parents=True, exist_ok=True)
        self.stack = ExitStack()
        self.weights, self.programs, self.relocs, self.pcs = (
            self.stack.enter_context((self.output / f"{name}.bin").open("wb"))
            for name in ("weights", "programs", "relocations", "tile_pc"))
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.stack.close()

    def buffer(self, rows, channels, packed=False):
        buf = Buffer(rows, channels, WORK, self.work_bytes, packed)
        self.work_bytes += align(buf.size, 64)
        return buf

    def add(self, name, kind, program, dst, checkpoint=False):
        image, relocs, markers = program.seal()
        if not program.tiles:
            raise ValueError(f"{name}: empty program")
        if any(image[r + 7] in (INPUT, OUTPUT) for r in relocs):
            self.external.append(len(self.operations))
        op = {"name": name, "kind": kind, "offset": self.programs.tell(),
              "bytes": len(image), "relocation": self.relocs.tell() // 4,
              "relocations": len(relocs), "tiles": program.tiles, "pc_map": self.pcs.tell()}
        if checkpoint and dst.region == WORK:
            op.update(tensor_offset=dst.offset, tensor_bytes=dst.size)
            self.checkpoints.append({"name": name, "bytes": dst.size,
                                     "shape": [dst.rows, dst.channels], "packed": dst.packed})
        self.operations.append(op)
        self.programs.write(image)
        self.relocs.write(relocs.tobytes())
        for stream in markers:
            self.pcs.write(stream.tobytes())

    def finish(self):
        debug = sum(c["bytes"] for c in self.checkpoints)
        code = self.programs.tell()
        metadata = {"model": self.model["architecture"], "dataset": str(self.directory.resolve()),
                    "dataset_samples": self.model["num_samples"], "files": self.model["files"],
                    "input_bytes": self.input.size, "logits_bytes": self.classes * 2,
                    "packed_points": self.input.packed, "elf": f"{self.name}.elf",
                    "report_magic": self.magic, "debug_bytes": debug,
                    "operations": self.operations, "checkpoints": self.checkpoints,
                    "work_bytes": self.work_bytes}
        (self.output / "model.json").write_text(json.dumps(metadata, indent=2) + "\n")
        defines = {"OP_COUNT": len(self.operations), "PROGRAM_BYTES": code,
                   "WORK_BYTES": self.work_bytes, "INPUT_BYTES": self.input.size,
                   "LOGITS_BYTES": self.classes * 2, "DATASET_SAMPLES": self.model["num_samples"],
                   "DEBUG_BYTES": debug, "EXTERNAL_OP_COUNT": len(self.external)}
        fields = ("offset", "bytes", "relocation", "relocations", "tensor_offset", "tensor_bytes")
        with (self.output / "assets.h").open("w") as f:
            for key, value in defines.items():
                f.write(f"#define {key} {value}u\n")
            f.write(f'#define REPORT_MAGIC "{self.magic}"\n')
            f.write(f"static const unsigned external_operations[] = {{{', '.join(map(str, self.external))}}};\n")
            f.write("static const struct operation operations[] = {\n")
            for op in self.operations:
                f.write("    {" + ", ".join(str(op.get(key, 0)) for key in fields) + "},\n")
            f.write("};\n")
        with (self.output / "assets.S").open("w") as f:
            f.write('.section .rodata.cnpu_inference,"a",@progbits\n')
            for symbol, file in (("weights", "weights"), ("templates", "programs"),
                                 ("relocations", "relocations")):
                path = json.dumps(str((self.output / (file + ".bin")).resolve()))
                f.write(f".balign 64\n.global {symbol}\n{symbol}:\n.incbin {path}\n")
        print(f"{len(self.operations)} groups per sample pair, {code:,} program bytes, "
              f"{self.work_bytes:,} workspace bytes per core")
