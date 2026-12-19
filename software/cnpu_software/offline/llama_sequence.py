"""Run a scripted Llama dialogue through the single-layer CNPU Validator."""

import argparse
import json
from pathlib import Path

import numpy as np

from .backend.binder import Lease
from .backend.program import WEIGHTS, WORK
from .backend.resources import Limits
from .backend.target import Target
from .bundle import load_bundle
from .check import bind_variant, choose_variant, load_bindings
from .compile import compile_bundle
from .models import llama_3_2_1b as llama
from .sim.interpreter import Interpreter

MODEL = "llama_3_2_1b"


def evaluate(bundle, payloads, target, lease, work, embeddings, *, seed=0, cores=None):
    metadata = bundle["kv_cache"]
    tensors = bundle["tensors"]
    dst = tensors[bundle["output"]]
    emit_logits = metadata.get("emit_logits", True)
    output = bytearray(dst["rows"] * dst["pitch"] if emit_logits else 0)
    source = llama.pack_sample(embeddings.tobytes(), tensors[bundle["input"]])
    # Keep committed cache rows. Uninitialized activations must not be consumed.
    work[metadata["bytes"]:] = b"\x00\x7e" * ((len(work) - metadata["bytes"]) // 2)
    machine = Interpreter(target, (payloads["weights.bin"], source, work, output))
    bindings = load_bindings(machine, payloads["programs.bin"], payloads["relocations.bin"],
                             bundle["images"], bundle["bindings"])
    cores = target.cores if cores is None else cores
    capacity = lease.size if lease is not None else 0
    for i, segment in enumerate(bundle["segments"]):
        variant = choose_variant(segment, cores, capacity)
        group, shared = bind_variant(machine, bindings, variant, range(cores), lease)

        prefixes = variant.get("resident_prefix_rows", {})

        def extent(name):
            tensor = tensors[name]
            offset = tensor["offset"]
            return (tensor["region"], offset + prefixes.get(name, 0) * tensor["pitch"],
                    offset + tensor["rows"] * tensor["pitch"])

        outputs = [name for name in segment["stage_outputs"] if name not in variant.get("resident_tensors", ())]
        scratch = [(WORK, offset, offset + metadata["prefix"] * metadata["pitch"])
                   for offset in metadata["offsets"].values() if metadata["prefix"]]
        region, low, high = extent(segment["output"])
        extra = [extent(name) for name in outputs if name != segment["output"]]
        allowed = [(WEIGHTS, 0, len(payloads["weights.bin"])), *scratch, *extra]
        allowed.extend(extent(name) for name in segment["inputs"])
        machine.audit_group(group, region, low, high - low, inputs=allowed, shared=shared,
                            extra_outputs=extra)
        machine.execute_group(group, shared=shared, seed=seed + i)

    if not emit_logits:
        return None
    result = np.frombuffer(output, "<f2", count=dst["cols"]).copy()
    if not np.isfinite(result).all():
        raise ValueError("non-finite decoded logits")
    return result


def scripted_dialogue(source, physical, limits, build, tokenizer, turns, *, shape_policy="fixed"):
    manifest = llama.read_manifest(source)
    config = manifest["llama"]
    tied = manifest["input_preprocessing"]["embedding_weight"]
    embedding = np.memmap(source / tied["file"], "<f2", "r", shape=tuple(tied["shape"]))
    target = limits.effective_target(physical)
    lease = Lease(target.shared_spm_base, target.shared_spm_bytes)
    configuration = {target.cores: (lease.size,)}
    history = []
    work = bytearray()

    def append(tokens, *, emit_logits):
        base = len(history)
        plan = llama.Window(base, len(tokens), emit_logits=emit_logits)
        output = build / f"kv_{plan.prefix}_{plan.rows}"
        compile_bundle(MODEL, source, physical, output, limits=limits, configurations=configuration,
                       validation_layers=1, window=plan, shape_policy=shape_policy)
        bundle, payloads, *_ = load_bundle(output, model=MODEL, source=source, expected_target=physical)
        end = bundle["work_bytes"]
        if end > len(work):
            work.extend(bytes(end - len(work)))
        result = evaluate(bundle, payloads, target, lease, work, embedding[tokens])
        if result is None:
            history.extend(tokens)
            print(f"KV {base} -> {len(history)}: cache-only prompt window", flush=True)
            return None
        expected = llama.validator_reference(source, manifest, embedding[history + tokens].tobytes())[1]
        error = np.abs(result.astype(np.float32) - expected.astype(np.float32))
        actual_token, expected_token = int(result.argmax()), int(expected.argmax())
        if actual_token != expected_token or error.mean() > .01 or error.max() > .05:
            raise ValueError(f"cache prefix {base}: Top-1 {actual_token}/{expected_token}, "
                             f"MAE {error.mean():.6g}, max {error.max():.6g}")
        history.extend(tokens)
        print(f"KV {base} -> {len(history)}: Top-1 {actual_token}, MAE {error.mean():.6g}, "
              f"max {error.max():.6g}", flush=True)
        return actual_token

    return drive_dialogue(tokenizer, turns, append, eos=config["eos_token_id"])


class DialogueInputError(ValueError):
    """A turn was rejected before appending any tokens."""


def replay_prompt(user):
    return f"User: {user}\nAssistant:"


class Dialogue:
    """Incremental greedy turns shared by scripted and interactive frontends."""

    def __init__(self, tokenizer, append, *, eos, format_prompt=None, trace_input=None):
        self.tokenizer = tokenizer
        self.append = append
        self.eos = eos
        self.format_prompt = format_prompt
        self.trace_input = trace_input
        self.committed = 0

    def turn(self, user, count):
        if (not isinstance(user, str) or not user or type(count) is not int or count <= 0
                or (self.format_prompt is not None and not user.strip())):
            raise DialogueInputError("each turn needs user text and a positive token limit")
        prompt = self.format_prompt(user) if self.format_prompt is not None else user
        tokens = self.tokenizer.encode(prompt, add_special_tokens=False)
        if not self.committed:
            tokens.insert(0, self.tokenizer.bos_token_id)
        before = self.committed
        if not tokens or self.committed + len(tokens) + count > llama.CACHE_TOKENS:
            raise DialogueInputError("dialogue exceeds the KV context limit or contains an empty token input")
        if self.trace_input is not None:
            self.trace_input(prompt, tokens, before)
        for start in range(0, len(tokens), llama.TOKENS):
            part = tokens[start:start + llama.TOKENS]
            candidate = self.append(part, emit_logits=start + len(part) == len(tokens))
            self.committed += len(part)
        response = []
        for _ in range(count):
            if type(candidate) is not int or not 0 <= candidate < llama.VOCAB:
                raise ValueError("invalid generated token")
            if candidate == self.eos:
                break
            response.append(candidate)
            candidate = self.append([candidate], emit_logits=True)
            self.committed += 1
        turn = {"user": user, "assistant": self.tokenizer.decode(response, skip_special_tokens=True),
                "token_ids": response, "cache_before": before, "cache_after": self.committed}
        if self.format_prompt is None:
            turn["input_token_ids"] = tokens
        return turn

    def reset(self, reset_cache):
        reset_cache()
        self.committed = 0


def drive_dialogue(tokenizer, turns, append, *, eos):
    """Submit each turn and commit each emitted non-EOS token."""
    if not isinstance(turns, list) or len(turns) < 2:
        raise ValueError("the scenario must contain at least two turns")
    dialogue = Dialogue(tokenizer, append, eos=eos, format_prompt=replay_prompt)
    return [dialogue.turn(entry["user"], entry["max_new_tokens"]) for entry in turns]


def main():
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--limits", type=Path)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--shape-policy", choices=("fixed", "adaptive"), default="fixed")
    parser.add_argument("--scenario", type=Path, required=True)
    args = parser.parse_args()
    turns = json.loads(args.scenario.read_text())["turns"]
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    result = scripted_dialogue(args.data, Target.load(args.target), Limits.load(args.limits),
                               args.build, tokenizer, turns, shape_policy=args.shape_policy)
    destination = args.build / "dialogue.json"
    destination.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(destination)


if __name__ == "__main__":
    main()
