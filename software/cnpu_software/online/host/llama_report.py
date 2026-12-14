"""Replay the FPGA scenario in the interpreter or check retained board diagnostics."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np

from offline.backend.resources import Limits
from offline.backend.target import Target
from offline.llama_sequence import Dialogue, drive_dialogue, replay_prompt
from offline.llama_session import InterpretedSession
from offline.llama_windows import ResidentWindows
from offline.models import llama_3_2_1b as llama
from .llama import DIAGNOSTIC, NO_TOKEN


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def interpret(data, target, limits, build, turns, tokenizer):
    start = monotonic()
    windows = ResidentWindows(data, target, limits, build / "resident")
    weight_prepare_seconds = monotonic() - start
    stats = []
    logits = {}

    with InterpretedSession.open(windows) as session:
        def append(ids, *, emit_logits):
            candidate = session.append(ids, emit_logits=emit_logits)
            if emit_logits:
                logits[f"window_{len(stats)}"] = session.logits
            stats.append({**session.stats, "input_ids": ids, "next_token": candidate})
            print(f"Interpreter {session.stats['prefix']} + {len(ids)}: {candidate}", flush=True)
            return candidate

        dialogue = Dialogue(tokenizer, append, eos=windows.manifest["llama"]["eos_token_id"],
                            format_prompt=replay_prompt)
        transcript = [dialogue.turn(turn["user"], turn["max_new_tokens"]) for turn in turns]
        scored = next(i for i, row in enumerate(stats) if row["next_token"] is not None)
        original_logits = logits[f"window_{scored}"]
        reset_start = len(stats)
        dialogue.reset(session.reset)
        reset = dialogue.turn(turns[0]["user"], 1)
        if (reset["token_ids"] != transcript[0]["token_ids"][:1]
                or not np.array_equal(original_logits, logits[f"window_{reset_start + scored}"])
                or not all(row["cached"] for row in stats[reset_start:])):
            raise ValueError("reset failed to reproduce the first response from cached programs")
    np.savez(build / "interpreter_logits.npz", **logits)
    write_json(build / "interpreter.json", {
        "weight_bytes": windows.bytes, "weight_sha256": windows.sha256,
        "weight_prepare_seconds": weight_prepare_seconds, "windows": stats[:reset_start],
        "transcript": transcript, "reset_replay": stats[reset_start:],
    })


def compare(data, build, turns, tokenizer):
    plan = json.loads((build / "plan.json").read_text())
    if not plan.get("diagnostics"):
        raise ValueError("comparison requires an ELF built with diagnostics")
    raw = (build / "board.bin").read_bytes()
    if len(raw) != plan["output_bytes"]:
        raise ValueError("board output size does not match the plan")
    windows = plan["windows"]
    interpreter_steps = json.loads((build / "interpreter.json").read_text())["windows"]
    paths_match = len(interpreter_steps) == len(windows) and all(
        replay["input_ids"] == planned["token_ids"] and replay["next_token"] == planned["next_token"]
        for replay, planned in zip(interpreter_steps, windows, strict=True))
    header_end = DIAGNOSTIC.size * len(windows)
    payload = iter(np.frombuffer(raw[header_end:], "<f2").reshape(-1, llama.VOCAB))
    rows = []
    prefix = 0
    with np.load(build / "interpreter_logits.npz") as interpreted:
        for index, (cycles, old, after, token, committed) in enumerate(
                DIAGNOSTIC.iter_unpack(raw[:header_end])):
            window = windows[index]
            expected = window["next_token"]
            row = {"index": index, "cycles": cycles, "cache_before": prefix,
                   "cache_after": committed, "old_kv_unchanged": cycles > 0 and old == after,
                   "old_kv_digest_before": f"{old:016x}", "old_kv_digest_after": f"{after:016x}",
                   "token_id": None if token == NO_TOKEN else token, "reference_token_id": expected}
            rows.append(row)
            prefix += len(window["token_ids"])
            if expected is None:
                continue
            actual = next(payload)
            fp32 = np.load(build / f"reference_{index}.npy")
            row["finite"] = bool(np.isfinite(actual).all())
            if row["finite"]:
                references = {"fp32": fp32}
                if paths_match:
                    references["interpreter"] = interpreted[f"window_{index}"]
                for name, reference in references.items():
                    delta = np.abs(actual.astype(np.float32) - reference)
                    row[name] = {"mae": float(delta.mean()), "max_abs": float(delta.max()),
                                 "top1": int(reference.argmax())}

    committed, valid = 0, paths_match
    for row, window in zip(rows, windows, strict=True):
        committed += len(window["token_ids"])
        valid &= (row["cycles"] > 0 and row["cache_after"] == committed and row["old_kv_unchanged"]
                  and row["token_id"] == window["next_token"])
        if window["next_token"] is not None:
            valid &= row["finite"] and all(
                name in row and row[name]["mae"] <= .01 and row[name]["max_abs"] <= .05
                and row[name]["top1"] == row["token_id"]
                for name in ("fp32", "interpreter"))
    transcript = []
    if valid:
        remaining = iter(zip(windows, rows, strict=True))

        def append(ids, *, emit_logits):
            step, result = next(remaining)
            if step["token_ids"] != ids or emit_logits != (result["token_id"] is not None):
                raise ValueError("board tokens do not reproduce the configured prompt and generation path")
            return result["token_id"]

        eos = llama.read_manifest(data)["llama"]["eos_token_id"]
        transcript = drive_dialogue(tokenizer, turns, append, eos=eos)
        if next(remaining, None) is not None:
            raise ValueError("unconsumed board results")
    write_json(build / "board_report.json", {"passed": valid, "interpreter_path_matches": paths_match,
                                            "windows": rows, "transcript": transcript})
    if not valid:
        raise ValueError("board diagnostics failed; see board_report.json")
    for turn in transcript:
        print(f"Assistant {turn['token_ids']}: {turn['assistant']!r} (KV {turn['cache_after']})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("interpret", "compare"))
    parser.add_argument("--scenario", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--target", type=Path)
    parser.add_argument("--limits", type=Path)
    args = parser.parse_args()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    turns = json.loads(args.scenario.read_text())["turns"]
    if args.operation == "interpret":
        if args.target is None:
            parser.error("interpret requires --target")
        interpret(args.data, Target.load(args.target), Limits.load(args.limits), args.build, turns, tokenizer)
    else:
        compare(args.data, args.build, turns, tokenizer)


if __name__ == "__main__":
    main()
