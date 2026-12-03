"""Build a CFOS asset bundle using the existing SharedSPM model test packer."""

import argparse
import json
from pathlib import Path
import sys
import tempfile

CNPU_TESTS = Path(__file__).resolve().parents[2] / "generators/cnpu/software/tests"
sys.path.insert(0, str(CNPU_TESTS))
from pack_shared_spm_mlp_model_test import build_test

ELF_ASSETS = {
    "mlp_params": ".rodata",
    "mlp_core0_program": ".data",
    "mlp_core1_program": ".data",
    "mlp_shared_program": ".data",
}


def build(data, selection, output):
    manifest = json.loads((data / "manifest.json").read_text())
    total = manifest["num_samples"]
    count = total if selection == "all" else int(selection)
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp)
        build_test(data, count, stage)
        asm = []
        for symbol, section in ELF_ASSETS.items():
            binary = output / f"{symbol}.bin"
            asm += [f".section {section}", ".balign 64", f".globl {symbol}",
                    f"{symbol}:", f".incbin {json.dumps(str(binary.resolve()))}"]
        (stage / "assets.S").write_text("\n".join(asm) + "\n")
        (stage / "model.json").write_text(json.dumps({
            "name": manifest["experiment_name"], "samples": count,
            "dataset_samples": total, "classes": manifest["layer_dims"][-1],
        }, indent=2) + "\n")
        (output / "mlp.elf").unlink(missing_ok=True)
        for path in stage.iterdir():
            path.replace(output / path.name)
    print(f"{manifest['experiment_name']}: packed {count}/{total} samples into {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("samples", help="sample count or all")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        build(args.data, args.samples, args.output)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")
