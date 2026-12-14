"""Validate the prepared CFOS ELFs and record their VCU128 memory layout offline."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import sys

from elftools.elf.elffile import ELFFile

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "software/cfos"))

from elf_load import allocate, parse
from platform_layout import DEFAULT, Layout


def interval(base, size):
    return {"base": hex(base), "end": hex(base + size), "bytes": size}


def image_layout(path, layout, *, runtime=False, input_size=0, output_size=0, symbols=()):
    with path.open("rb") as stream:
        image = parse(stream, layout, runtime=runtime)
        table = ELFFile(stream).get_section_by_name(".symtab")
        objects = {}
        for name in symbols:
            matches = table.get_symbol_by_name(name) or []
            candidates = [entry for entry in matches if entry["st_info"]["type"] in ("STT_OBJECT", "STT_NOTYPE")
                          and entry["st_shndx"] != "SHN_UNDEF"]
            if len(candidates) != 1:
                raise ValueError(f"{path}: wanted one ELF symbol named {name}")
            entry = candidates[0]
            objects[name] = interval(entry["st_value"], entry["st_size"])
        record = {"entry": hex(image.entry), "segments": [
            {**interval(segment.addr, segment.size), "load_bytes": segment.filesz}
            for segment in image.segments
        ], "symbols": objects}
        if not runtime:
            _, stack, stack_size, inbox, in_size, outbox, out_size, _ = allocate(
                image, layout, harts=1, stack_size=16384, input_size=input_size, output_size=output_size)
            record.update(stack=interval(stack, stack_size), input=interval(inbox, in_size),
                          output=interval(outbox, out_size))
        return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    args = parser.parse_args()
    package = args.package
    layout = Layout.read(DEFAULT)
    chat = json.loads((package / "interactive/manifest.json").read_text())
    replay = json.loads((package / "replay/plan.json").read_text())
    records = {
        "cfos/cfos.elf": image_layout(package / "cfos/cfos.elf", layout, runtime=True),
        "cfos/console.elf": image_layout(package / "cfos/console.elf", layout, input_size=65536, output_size=65536),
        "replay/app.elf": image_layout(package / "replay/app.elf", layout, input_size=replay["input_bytes"],
                                       output_size=replay["output_bytes"]),
        "interactive/app.elf": image_layout(package / "interactive/app.elf", layout,
                                            input_size=chat["console_buffer_bytes"],
                                            output_size=chat["console_buffer_bytes"],
                                            symbols=("weights", "work", "programs", "instances", "relocations", "logits")),
    }
    interactive = records["interactive/app.elf"]["symbols"]
    work = int(interactive["work"]["base"], 16)
    weights = int(interactive["weights"]["base"], 16)
    if interactive["work"]["bytes"] != chat["work_bytes"]:
        raise ValueError("interactive work arena differs from manifest")
    interactive["weights"] = interval(weights, chat["weight_bytes"])
    interactive["kv_cache"] = interval(work, chat["cache_bytes"])
    interactive["window_constants"] = interval(weights + chat["weight_bytes"], 64 * 1024)
    for name, region in interactive.items():
        if not any(int(segment["base"], 16) <= int(region["base"], 16)
                   <= int(region["end"], 16) <= int(segment["end"], 16)
                   for segment in records["interactive/app.elf"]["segments"]):
            raise ValueError(f"interactive region {name} is outside ELF allocation")
    (package / "memory_layout.json").write_text(json.dumps({
        "HBM": interval(layout.memory_base, layout.memory_size), "files": records,
    }, indent=2) + "\n")
    names = [*records, "interactive/manifest.json", "replay/input.bin", "replay/plan.json",
             "scenario.json", "target.json", "resources.json"]
    with (package / "SHA256SUMS").open("w") as listing:
        for name in names:
            with (package / name).open("rb") as stream:
                digest = file_digest(stream, "sha256").hexdigest()
            listing.write(f"{digest}  {name}\n")


if __name__ == "__main__":
    main()
