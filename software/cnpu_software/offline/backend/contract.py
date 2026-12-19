"""Read the same numeric CNPU interface definitions as the RTL."""
import hashlib
from pathlib import Path

DEFINITIONS = (Path(__file__).resolve().parents[4]
               / "generators/cnpu/src/main/resources/cnpu-contract.properties")
def definitions(path):
    return [line for raw in path.read_text().splitlines()
            if (line := raw.strip()) and not line.startswith("#")]


_lines = sorted(definitions(DEFINITIONS))
_shaped_lines = sorted(_lines + definitions(DEFINITIONS.with_name("cnpu-shaped-mxu.properties")))
VALUES = {key: int(value, 0) for key, value in (line.split("=", 1) for line in _shaped_lines)}


def fingerprint(fields=(), *, size, shaped=False):
    lines = _shaped_lines if shaped else _lines
    return int.from_bytes(hashlib.sha256("\n".join([*lines, *map(str, fields)]).encode()).digest()[:size], "big")


PROGRAM_TAG = fingerprint(size=4)
SHAPED_PROGRAM_TAG = fingerprint(size=4, shaped=True)
SHAPES = ((8, 16, 1), (32, 4, 1), (4, 32, 1))


def write_c_header(path, *, shaped=False):
    tag = SHAPED_PROGRAM_TAG if shaped else PROGRAM_TAG
    path.write_text("/* Generated from the CNPU ISA definitions. */\n"
                    "#ifndef CNPU_CONTRACT_H\n#define CNPU_CONTRACT_H\n"
                    + "".join(f"#define CNPU_{key} {value:#x}u\n" for key, value in VALUES.items())
                    + f"#define CNPU_SHAPED_MXU {int(shaped)}\n"
                    + f"#define CNPU_PROGRAM_TAG {tag:#x}u\n#endif\n")
