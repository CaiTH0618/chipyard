"""Compile and inventory assets independently of the service ELF."""
import json

from offline.backend.contract import write_c_header
from offline.backend.resources import KIB, Limits
from offline.compile import compile_bundle
from .runner import DEFAULT_PAIR, SERVE_MODELS, pack_assets
from benchmarks.mem_bw.assets import pack_cases
from .wire import write_header, write_serve_header

PROFILES = ("default", "shared-512k", "private-256k", "private-384k")
PRIVATE_ONLY = Limits(384 * KIB, 0, (0,))


SERVICE_CAPACITY = {"WORK_BYTES": 96 << 20, "REQUEST_WORK_BYTES": 48 << 20,
                    "MAX_IMAGE_BYTES": 4 << 20, "INPUT_BYTES": 3 << 20, "LOGITS_STRIDE": 2048}
SHAPED_BUFFER_FIELDS = ("WORK_BYTES", "REQUEST_WORK_BYTES", "MAX_IMAGE_BYTES")


def write_runtime(directory, target, *, shape_policy=None):
    directory.mkdir(parents=True, exist_ok=True)
    limits = SERVICE_CAPACITY | {
        "SHARED_BASE": target.shared_spm_base, "GLOBAL_EVENTS": target.global_events,
        "TARGET_MMIO_BASE": target.mmio_base, "PRIVATE_CAPACITY": target.spad_bytes,
        "SHARED_CAPACITY": target.shared_spm_bytes, "PRIVATE_SPM_BYTES": 128 << 10,
    }
    manifest = directory / "plan.json"
    if target.shaped and manifest.is_file():
        plan = json.loads(manifest.read_text())
        if plan["target"] != target.contract_tag:
            raise ValueError("service assets were built for another CNPU target")
        if shape_policy is not None and plan.get("shape_policy") != shape_policy:
            raise ValueError("service assets and Rocket runtime use different MXU shape policies")
        for field in SHAPED_BUFFER_FIELDS:
            limits[field] = plan.get(field.lower(), limits[field])
    (directory / "assets.h").write_text("".join(f"#define {key} {value}u\n" for key, value in limits.items())
                                         + f"#define TARGET_CONTRACT_TAG UINT64_C({target.contract_tag:#x})\n")
    write_c_header(directory / "cnpu_contract.h", shaped=target.shaped)
    write_header(directory / "cnpu_wire.h")
    write_serve_header(directory / "serve_wire.h")
    pack_cases(directory, target, headers=True, payloads=False)


def pack_profiles(build, data, target, limits=None, *, shape_policy="fixed"):
    base = Limits.load(limits)
    half = base.shared_spm_pool_bytes // 2
    if base.private_spad_bytes_per_core != 128 * KIB or half != 512 * KIB:
        raise ValueError("serve-app requires the default 128 KiB / 1 MiB model bundle")
    reduced = Limits(128 * KIB, half, (0, half // 2, half))
    expanded = Limits(256 * KIB, base.shared_spm_pool_bytes, base.shared_spm_lease_sizes_bytes)
    default_models, private_models = build / "serve-models", build / "private-models"
    private_only_models = build / "private-only-models"
    for root, profile in ((default_models, base), (private_models, expanded), (private_only_models, PRIVATE_ONLY)):
        for name in SERVE_MODELS:
            compile_bundle(name, data / name, target, root / name, limits=profile, serve=True, shape_policy=shape_policy,
                           configurations={n: profile.shared_spm_lease_sizes_bytes for n in range(1, 5)})
    plans, assets = [], []
    roots = (default_models, default_models, private_models, private_only_models)
    for name, root, profile in zip(PROFILES, roots, (base, reduced, expanded, PRIVATE_ONLY), strict=True):
        stage = build / name
        stage.mkdir(parents=True, exist_ok=True)
        limits_file = stage / "resources.json"
        limits_file.write_text(json.dumps(profile.record()))
        pack_assets(stage, root, data, (0, 0), target, limits=limits_file,
                    core_ratio="2:2", pair=DEFAULT_PAIR, serve=True)
        folder = stage / "online"
        plans.append(json.loads((folder / "plan.json").read_text()))
        assets.append(folder)
    merge_profiles(build / "online", target.contract_tag, plans, assets, data=data, target=target,
                   shape_policy=shape_policy)


def merge_profiles(directory, target_tag, plans, assets, *, data=None, target=None, shape_policy="fixed"):
    directory.mkdir(parents=True, exist_ok=True)
    definitions = [plan["serve_assets"]["defines"] for plan in plans]
    input_sizes = plans[0]["serve_assets"]["input_sizes"]
    def model_interface(plan):
        return [(m["name"], {"shared_rows": 0, "shared_offset": 0} | m["serve_input"],
                 m["output_cols"], m.get("subgraphs")) for m in plan["models"]]

    interface = model_interface(plans[0])
    for plan in plans:
        if (model_interface(plan) != interface
                or plan["serve_assets"]["input_sizes"] != input_sizes):
            raise ValueError("inconsistent model interface across SRAM profiles")
    capacities = SERVICE_CAPACITY.copy()
    if target and target.shaped:
        # Shaped lowering splits some fused graphs and emits extra operand
        # packing. Size HBM workspaces and image slots from the packed assets.
        for field in SHAPED_BUFFER_FIELDS:
            capacities[field] = max(row[field] for row in definitions)
    for key, capacity in capacities.items():
        if any(row[key] > capacity for row in definitions):
            raise ValueError(f"model assets exceed service capacity for {key}")
    manifest_data = {"profiles": dict(zip(PROFILES, plans, strict=True)), "vision_timing": True}
    if target and target.shaped:
        manifest_data.update({field.lower(): capacities[field] for field in SHAPED_BUFFER_FIELDS})
        manifest_data["shape_policy"] = shape_policy
    if data is not None:
        from .serve_llama import pack_llama
        manifest_data["llama"] = pack_llama(directory, data / "llama_3_2_1b", target, shape_policy=shape_policy)
    if target is not None:
        manifest_data["membw"] = pack_cases(directory, target)
    manifest_data["target"] = target_tag
    manifest_data["asset_dirs"] = [str(folder.resolve()) for folder in assets]
    (directory / "plan.json").write_text(json.dumps(manifest_data, indent=2))
