"""Exercise Llama's Host and Rocket session with real window assets and a mock CNPU in QEMU."""

import argparse
from contextlib import ExitStack
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[4]
CFOS = ROOT / "software/cfos"
CNPU = ROOT / "software/cnpu_software"
sys.path[:0] = [str(CFOS), str(CFOS / "tests"), str(CNPU)]

from cfos import Session
from console import open_console
from elf_load import parse
from offline.backend.resources import Limits
from offline.backend.target import Target
from online.host.llama_chat import BUFFER_BYTES, Conversation, WindowPackets, run_turns
from platform_layout import DEFAULT, Layout
from test_cfos import EmulatedBoard
from transformers import AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interactive", type=Path, required=True)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--limits", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--scenario", type=Path, required=True)
    args = parser.parse_args()

    args.build.mkdir(parents=True, exist_ok=True)
    profile = args.build / "profile.json"
    layout = replace(Layout.read(DEFAULT), resident_base=0x80000000, memory_base=0x80000000,
                     memory_size=4 << 30, dtb_base=0x1000, dtb_size=0x1FFFFF000)
    profile.write_text(json.dumps(vars(layout)))
    elf = args.build / "mock.elf"
    rocket = CNPU / "online/rocket"
    subprocess.run(
        ["make", "-C", CFOS, "all", "app", f"PROFILE={profile}", f"BUILD={args.build}",
         f"APP_ELF={elf}", f"APP_SRCS={rocket / 'llama_chat.c'} {rocket / 'llama_bind.c'} {rocket / 'runtime.c'} "
         f"{CNPU / 'tests/llama_chat_device.c'} {args.interactive / 'assets.S'}",
         f"APP_FLAGS=-I{args.interactive} -I{rocket}"], check=True)
    packets = WindowPackets(args.data, Target.load(args.target), Limits.load(args.limits),
                            args.build / "windows", json.loads((args.interactive / "manifest.json").read_text()))
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    eos = packets.windows.manifest["llama"]["eos_token_id"]
    try:
        with ExitStack() as stack, elf.open("rb") as stream:
            board = EmulatedBoard(stack, layout, args.build / "ram", args.build / "cfos.elf", 2)
            session = Session(board, layout)
            boot = session.boot(args.build / "cfos.elf", 10)
            with open_console(session, stream, parse(stream, layout), BUFFER_BYTES, 60) as channel:
                chat = Conversation(channel, packets, tokenizer, eos=eos)
                scripted = run_turns(chat, args.scenario, 3)
                if (len(scripted) < 2 or scripted[1]["cache_before"] != scripted[0]["cache_after"]
                        or not any(not row["score"] for row in chat.stats)):
                    raise ValueError("script must cover multiple turns and a cache-only prompt window")
                with patch("builtins.input", side_effect=["/reset", "Hello", "Continue", "/exit"]):
                    terminal = run_turns(chat, None, 2)
                if (len(terminal) != 2 or terminal[0]["cache_before"] != 0
                        or terminal[1]["cache_before"] != terminal[0]["cache_after"]
                        or any(token != 578 for turn in (*scripted, *terminal) for token in turn["token_ids"])):
                    raise ValueError("interactive reset or token exchange failed")
                if chat.finish() != 0:
                    raise RuntimeError("Llama mock failed to exit cleanly")
            if session.ready().session != boot.session or session.ready().done != 1:
                raise RuntimeError("CFOS session changed or loaded more than one ELF")
            (args.build / "report.json").write_text(json.dumps({
                "device": "QEMU mock CNPU", "cfos_runs": 1, "scripted": scripted,
                "terminal": terminal, "windows": chat.stats,
            }, indent=2) + "\n")
    finally:
        (args.build / "ram").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
