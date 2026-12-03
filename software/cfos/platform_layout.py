"""Platform layout shared by the firmware build, SDK and Host."""
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT = ROOT / "profiles/vcu128.json"
MAX_HARTS = 64
RESIDENT_STACK = 4096
MAILBOX_OFFSET = 65536
MAILBOX_REGION = 8192


@dataclass(frozen=True)
class Layout:
    resident_base: int
    resident_size: int
    memory_base: int
    memory_size: int
    dtb_base: int
    dtb_size: int
    mailbox_offset: int = MAILBOX_OFFSET
    hart_limit: int = MAX_HARTS

    @property
    def resident_end(self):
        return self.resident_base + self.resident_size

    @property
    def mailbox(self):
        return self.resident_base + self.mailbox_offset

    @property
    def memory_end(self):
        return self.memory_base + self.memory_size

    @property
    def app_base(self):
        if self.resident_base == self.memory_base:
            return self.resident_end
        return self.memory_base

    @property
    def layout_id(self):
        values = vars(self).copy()
        if self.mailbox_offset == MAILBOX_OFFSET and self.hart_limit == MAX_HARTS:
            del values["mailbox_offset"], values["hart_limit"]
        encoded = json.dumps(values, sort_keys=True).encode()
        return int.from_bytes(hashlib.sha256(encoded).digest()[:8], "little")

    @classmethod
    def read(cls, path):
        raw = json.loads(path.read_text())
        values = {key: int(value, 0) if isinstance(value, str) else value
                  for key, value in raw.items()}
        layout = cls(**values)
        if any(type(x) is not int or not 0 <= x < 2**63 or x % 4096 for key, x in values.items() if key != "hart_limit"):
            raise ValueError("platform addresses and sizes must be page-aligned integers")
        if (type(layout.hart_limit) is not int or not 1 <= layout.hart_limit <= MAX_HARTS
                or layout.mailbox_offset < 4096
                or layout.resident_size < layout.mailbox_offset + MAILBOX_REGION
                                          + layout.hart_limit * RESIDENT_STACK
                or not layout.app_base < layout.memory_end <= 2**63
                or not 40 <= layout.dtb_size <= 2**63 - layout.dtb_base):
            raise ValueError("platform memory window is too small or out of range")
        if (layout.resident_base != layout.memory_base and
                layout.resident_base < layout.memory_end and
                layout.memory_base < layout.resident_end):
            raise ValueError("resident memory must be separate or a prefix of experiment memory")
        if layout.resident_end > 2**63:
            raise ValueError("resident window out of range")
        return layout

    def generate(self, directory):
        values = {
            "CFOS_LAYOUT_ID": self.layout_id,
            "CFOS_RESIDENT_BASE": self.resident_base,
            "CFOS_MAILBOX_ADDR": self.mailbox,
            "CFOS_STACK_BASE": self.mailbox + MAILBOX_REGION,
            "CFOS_STACK_TOP": self.mailbox + MAILBOX_REGION + self.hart_limit * RESIDENT_STACK,
            "CFOS_HART_LIMIT": self.hart_limit,
            "CFOS_STACK_SHIFT": RESIDENT_STACK.bit_length() - 1,
            "CFOS_DTB_BASE": self.dtb_base,
            "CFOS_DTB_END": self.dtb_base + self.dtb_size,
            "CFOS_APP_BASE": self.app_base,
            "CFOS_APP_END": self.memory_end,
        }
        directory.mkdir(parents=True, exist_ok=True)
        files = {
            "platform.h": "".join(f"#define {key} {value:#x}\n" for key, value in values.items()),
            "platform.ld": "".join(f"{key} = {value:#x};\n" for key, value in values.items()
                                   if key != "CFOS_LAYOUT_ID"),
        }
        for name, content in files.items():
            path = directory / name
            if not path.exists() or path.read_text() != content:
                path.write_text(content)


if __name__ == "__main__":
    Layout.read(Path(sys.argv[1])).generate(Path(sys.argv[2]))
