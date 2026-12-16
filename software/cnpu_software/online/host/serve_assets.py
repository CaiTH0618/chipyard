"""Resolve a startup configuration into one bounded Rocket registry."""
import json
import struct
from pathlib import Path

from offline.backend.target import align
from offline.bundle import file_digest

OFFER = struct.Struct("<3Q")
PROFILE_CAPACITY = 8
VISION_CAPACITY = 16
SYMBOLS = ("weights", "programs", "relocations", "patch_groups", "bindings", "models", "segments", "configurations")
PROFILE = struct.Struct("<16Q21I4x")
LLAMA = struct.Struct("<6Q6IQ")
LLAMA_TAIL = struct.Struct("<" + "I" * (32 * 10 + 16 * 4))
SPAN = struct.Struct("<2Q")
REGISTRY_SIZE = 3640


def prepare_registry(directory, config):
    plan = json.loads((directory / "plan.json").read_text())
    names = list(plan["profiles"])
    catalog = plan["profiles"][names[0]]["models"]
    if not 1 <= len(names) <= PROFILE_CAPACITY or len(catalog) > VISION_CAPACITY:
        raise ValueError("asset inventory exceeds registry capacity")
    selected = config["models"]
    rows = {model["id"]: model for model in selected}
    supported = {model["name"] for model in catalog}
    llama_name = "llama_3_2_1b"
    if not rows or len(rows) != len(selected) or set(rows) - (supported | {llama_name}):
        raise ValueError("startup configuration has missing, duplicate or unknown models")

    def mask(row):
        if row is None:
            return 0
        allowed = row["profiles"]
        if not allowed or len(allowed) != len(set(allowed)) or set(allowed) - set(names):
            raise ValueError(f"invalid profile list for {row['id']}")
        if names[0] not in allowed or not 1 <= row["cost"] <= 100000:
            raise ValueError(f"{row['id']} requires a startup profile and a valid scheduling cost")
        return sum(1 << names.index(profile) for profile in allowed)

    files, by_digest = [], {}
    size = 0

    def add(path, expected=None):
        nonlocal size
        path = Path(path)
        digest = file_digest(path)
        if expected and digest != expected:
            raise ValueError(f"asset digest differs from inventory: {path}")
        length = path.stat().st_size
        if digest not in by_digest:
            offset = align(size, 64)
            size = offset + length
            by_digest[digest] = (offset, length)
            files.append((offset, length, path, digest))
        return by_digest[digest]

    records = []
    for model, size_in in zip(catalog, plan["profiles"][names[0]]["serve_assets"]["input_sizes"], strict=True):
        row = rows.get(model["name"])
        records.append(struct.pack("<4I", size_in if row else 0, row["cost"] if row else 0, mask(row), 0))
    records.extend([bytes(16)] * (VISION_CAPACITY - len(records)))

    for profile, folder in zip(plan["profiles"].values(), plan["asset_dirs"], strict=True):
        spans = [add(Path(folder) / f"{name}.bin", profile["packed_sha256"].get(name)) for name in SYMBOLS]
        assets = profile["serve_assets"]
        limits = assets["defines"]
        configs = assets["configs"]
        records.append(PROFILE.pack(*(value for span in spans for value in span),
                                    *(limits[key] for key in ("BINDING_COUNT", "CONFIG_COUNT", "SEGMENT_COUNT",
                                                               "PRIVATE_SPM_BYTES", "SHARED_POOL_BYTES")),
                                    *configs, *([0] * (VISION_CAPACITY - len(configs)))))
    records.extend([bytes(PROFILE.size)] * (PROFILE_CAPACITY - len(names)))

    llm = plan.get("llama")
    row = rows.get(llama_name)
    if row:
        if not llm or set(row["profiles"]) - set(llm.get("profiles", [names[0]])):
            raise ValueError("Llama lacks programs for a declared profile")
        hash_keys = {"windows": "window_sha256", "weights": "weights_file_sha256", "embedding": "embedding_sha256"}
        fields = [add(llm["files"][name], llm[hash_keys[name]])
                  for name in ("windows", "weights", "embedding")]
        records.append(LLAMA.pack(*(value for span in fields for value in span), mask(row), row["cost"], llm["eos"],
                                  llm["rope"], llm["lut"], llm.get("shared_bytes", 1 << 20), llm["weight_bytes"]))
        records.append(LLAMA_TAIL.pack(*(value for run in llm["rows"] + llm["attention"] for value in run)))
    else:
        records.append(bytes(LLAMA.size + LLAMA_TAIL.size))
        plan["llama"] = None
    records.append(SPAN.pack(*add(directory / "membw.bin")))
    wire = struct.pack("<2Q2I", plan["target"], size, len(names), len(catalog)) + b"".join(records)
    if len(wire) != REGISTRY_SIZE:
        raise ValueError("incompatible registry descriptor size")
    plan["registered"] = rows
    return plan, wire, files, size
