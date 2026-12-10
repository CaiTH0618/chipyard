"""Read the same numeric CNPU interface definitions as the RTL."""
import hashlib
from pathlib import Path

DEFINITIONS = (Path(__file__).resolve().parents[4]
               / "generators/cnpu/src/main/resources/cnpu-contract.properties")
_lines = sorted(line for line in (raw.strip() for raw in DEFINITIONS.read_text().splitlines())
                if line and not line.startswith("#"))
VALUES = {key: int(value, 0) for key, value in (line.split("=", 1) for line in _lines)}


def fingerprint(fields=(), *, size):
    return int.from_bytes(hashlib.sha256("\n".join([*_lines, *map(str, fields)]).encode()).digest()[:size], "big")


PROGRAM_TAG = fingerprint(size=4)


def write_c_header(path):
    path.write_text("/* Generated from cnpu-contract.properties. */\n"
                    "#ifndef CNPU_CONTRACT_H\n#define CNPU_CONTRACT_H\n"
                    + "".join(f"#define CNPU_{key} {value:#x}u\n" for key, value in VALUES.items())
                    + f"#define CNPU_PROGRAM_TAG {PROGRAM_TAG:#x}u\n#endif\n")
