"""Create separate service inventories without touching validation assets."""
import json
import shutil
import sys
from offline.backend.resources import Limits, KIB
from offline.backend.target import Target
from online.host.serve_profiles import PRIVATE_ONLY, SHAPED_BUFFER_FIELDS
from online.host.serve_llama import pack_llama
from online.host.runner import pack_assets, DEFAULT_PAIR
from .shape import BUILD, DATA

BALANCED = "private-256k-pool-512k"


def build(policy, name):
    src = BUILD / policy / "serve"
    dst = BUILD.parent / "budget" / policy / name
    folder = dst / "online"
    folder.mkdir(exist_ok=True, parents=True)
    plan = json.loads((src / "online/plan.json").read_text())
    target = Target.load(BUILD.parent / "target.json")
    assert target.contract_tag == plan["target"] and plan["shape_policy"] == policy
    if name == BALANCED:
        limits = Limits(256*KIB, 512*KIB, (0, 256*KIB, 512*KIB))
        stage = dst / "vision"
        stage.mkdir(exist_ok=True)
        (stage / "resources.json").write_text(json.dumps(limits.record()))
        pack_assets(stage, src / "private-models", DATA, (0,0), target,
                    core_ratio="2:2", pair=DEFAULT_PAIR, serve=True)
        assets = stage / "online"
        profile = json.loads((assets / "plan.json").read_text())
        for key in SHAPED_BUFFER_FIELDS:
            assert profile["serve_assets"]["defines"][key] <= plan[key.lower()]
        plan["llama"] = None
    else:
        profile = plan["profiles"][name]
        assets = src / name / "online"
        if name == "private-384k":
            plan["llama"] = pack_llama(folder, DATA / "llama_3_2_1b", target, shape_policy=policy, limits=PRIVATE_ONLY)
        else:
            assert name == "default"
        plan["llama"]["profiles"] = [name]
    plan["profiles"] = {name:profile}
    plan["asset_dirs"] = [str(assets.resolve())]
    for filename in ("membw.bin", "app.elf"):
        shutil.copy2(src / "online" / filename, folder / filename)
    config = json.loads(open("configs/serve-mixed.json").read())
    if not plan["llama"]:
        config["models"] = [m for m in config["models"] if m["id"] != "llama_3_2_1b"]
    for row in config["models"]:
        row["profiles"] = [name]
        if row["id"] == "llama_3_2_1b":
            row["cost"] = 1  # priority between MobileNetV2 and ResNet50 at 32 tokens
    (dst / "config.json").write_text(json.dumps(config, indent=2))
    (folder / "plan.json").write_text(json.dumps(plan, indent=2))
    print(dst, flush=True)


def combine(policy):
    src = BUILD / policy / "serve"
    dst = BUILD.parent / "budget" / policy / BALANCED
    plan = json.loads((dst / "online/plan.json").read_text())
    original = json.loads((src / "online/plan.json").read_text())
    plan["profiles"]["private-384k"] = original["profiles"]["private-384k"]
    plan["asset_dirs"] = [str((dst / "vision/online").resolve()), str((src / "private-384k/online").resolve())]
    config = json.loads((dst / "config.json").read_text())
    for row in config["models"]:
        row["profiles"] = list(plan["profiles"])
    (dst / "config.json").write_text(json.dumps(config, indent=2))
    (dst / "online/plan.json").write_text(json.dumps(plan, indent=2))


if __name__ == "__main__":
    if sys.argv[2] == "combine":
        combine(sys.argv[1])
    else:
        build(*sys.argv[1:])
