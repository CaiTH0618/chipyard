"""Exercise live coherent HBM exchanges using the unmodified CFOS run command."""

import argparse
from contextlib import ExitStack
from pathlib import Path
import secrets
import struct
import subprocess
import sys
from tempfile import NamedTemporaryFile
import time

ROOT = Path(__file__).resolve().parents[4]
CFOS = ROOT / "software/cfos"
sys.path.insert(0, str(CFOS))

from cfos import Session
from elf_load import allocate, parse
from platform_layout import DEFAULT, Layout
from xdma import XDMA


WORD = struct.Struct("<Q")
PAIR = struct.Struct("<2Q")
READY_XOR = 0x65AC02D1BCF49E37
REPLY_XOR = 0xF6492CAD1765BE80


def wait_for(session, cookie, read, expected, child, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if session.ready().session != cookie:
            raise RuntimeError("CFOS session changed")
        finished = child.poll() is not None
        if read() == expected:
            return
        if finished:
            raise RuntimeError("probe exited before acknowledging")
        time.sleep(.001)
    raise TimeoutError("probe acknowledgement timed out")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("elf", type=Path)
    parser.add_argument("--device", default="/dev/xdma0")
    args = parser.parse_args()
    layout = Layout.read(DEFAULT)
    with args.elf.open("rb") as stream:
        image = parse(stream, layout)
    _, _, _, inbox, _, outbox, _, _ = allocate(image, layout, harts=1, stack_size=16384,
                                              input_size=128, output_size=128)
    nonce = secrets.randbits(64) or 1
    with ExitStack() as stack:
        input_file = stack.enter_context(NamedTemporaryFile(dir=args.elf.parent, prefix=".probe-"))
        input_file.write(WORD.pack(nonce).ljust(128, b"\0"))
        input_file.flush()
        command = [sys.executable, str(CFOS / "cfos.py"), "--device", args.device,
                   "--timeout", "30", "run", str(args.elf), "--harts", "1",
                   "--input", input_file.name, "--output-bytes", "128"]
        board = XDMA(stack, args.device)
        session = Session(board, layout)
        initial = session.ready()
        if initial.staging != initial.done or initial.submitted != initial.done:
            raise RuntimeError("CFOS already has a pending experiment")
        with subprocess.Popen(command) as child:
            wait_for(session, initial.session, lambda: board.read(outbox, WORD.size),
                     WORD.pack(nonce ^ READY_XOR), child, 5)
            for seq in range(1, 5):
                payload = secrets.randbits(64)
                board.write(inbox + WORD.size, PAIR.pack(payload, payload ^ nonce ^ seq))
                board.write(inbox + 64, WORD.pack(seq))
                wait_for(session, initial.session, lambda: board.read(outbox + 64, WORD.size),
                         WORD.pack(seq), child, 5)
                reply = PAIR.unpack(board.read(outbox + WORD.size, PAIR.size))
                if reply != (payload ^ nonce ^ REPLY_XOR, payload ^ (2**64 - 1)):
                    raise RuntimeError(f"stale or incorrect HBM response at sequence {seq}")
                print(f"XDMA/Rocket HBM exchange {seq}/4 passed", flush=True)
            if child.wait(timeout=10):
                raise RuntimeError("CFOS probe failed")
        done = session.ready()
        if done.session != initial.session or done.done != initial.done + 1 or done.submitted != done.done:
            raise RuntimeError("probe did not leave CFOS ready")


if __name__ == "__main__":
    main()
