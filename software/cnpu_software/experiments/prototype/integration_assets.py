"""Reuse existing shaped programs and isolate each Llama window library."""
import json
import shutil
import sys

from .budget_assets import (BUILD, DATA, KIB, Limits, Target, pack_assets, DEFAULT_PAIR,
                            pack_llama, BALANCED, SHAPED_BUFFER_FIELDS, build)

COMPACT = "private-only-256k"
PRIVATE = "private-384k"


def prepare(shape, profile):
    if profile == PRIVATE:
        build(shape, profile)
        return
    src = BUILD / shape / "serve"
    dst = BUILD.parent / "integration" / shape / profile
    folder = dst / "online"
    folder.mkdir(parents=True, exist_ok=True)
    target = Target.load(BUILD.parent / "target.json")
    plan = json.loads((src / "online/plan.json").read_text())
    assert target.contract_tag == plan["target"] and plan["shape_policy"] == shape
    if profile == COMPACT:
        stage = dst / "vision"
        stage.mkdir(exist_ok=True)
        (stage / "resources.json").write_text(json.dumps(Limits(256*KIB, 0, (0,)).record()))
        pack_assets(stage, src / "private-models", DATA, (0, 0), target,
                    core_ratio="2:2", pair=DEFAULT_PAIR, serve=True)
        plan["profiles"] = {COMPACT: json.loads((stage / "online/plan.json").read_text()),
                            "shared-512k": plan["profiles"]["shared-512k"]}
        plan["asset_dirs"] = [str((p / "online").resolve()) for p in (stage, src / "shared-512k")]
        plan["llama"] = None
        config = json.loads(open("configs/serve-vision-storage.json").read())
    else:
        assert profile == BALANCED
        stage = BUILD.parent / "budget" / shape / BALANCED / "vision"
        plan["profiles"] = {BALANCED: json.loads((stage / "online/plan.json").read_text())}
        plan["asset_dirs"] = [str((stage / "online").resolve())]
        limits = Limits(256*KIB, 512*KIB, (0, 256*KIB, 512*KIB))
        plan["llama"] = pack_llama(folder, DATA / "llama_3_2_1b", target, shape_policy=shape, limits=limits)
        plan["llama"]["profiles"] = [BALANCED]
        config = json.loads(open("configs/serve-mixed.json").read())
        config["models"][-1]["cost"] = 1
    for entry in plan["profiles"].values():
        for key in SHAPED_BUFFER_FIELDS:
            assert entry["serve_assets"]["defines"][key] <= plan[key.lower()]
    for row in config["models"]:
        row["profiles"] = list(plan["profiles"])
    for name in ("app.elf", "membw.bin"):
        shutil.copy2(src / "online" / name, folder / name)
    (dst / "config.json").write_text(json.dumps(config, indent=2))
    (folder / "plan.json").write_text(json.dumps(plan, indent=2))
    print(dst, flush=True)


if __name__ == "__main__":
    prepare(*sys.argv[1:])
