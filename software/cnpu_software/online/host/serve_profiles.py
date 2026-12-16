"""Preload independently audited SRAM assets in one service ELF."""
import json

from offline.backend.contract import write_c_header
from offline.backend.resources import KIB, Limits
from offline.compile import compile_bundle
from .runner import DEFAULT_PAIR, SERVE_MODELS, app_marker, pack_assets
from benchmarks.mem_bw.assets import pack_cases
from .wire import write_header, write_serve_header

PROFILES = ("default", "shared-512k", "private-256k")
SYMBOLS = ("weights", "programs", "relocations", "patch_groups", "bindings", "models",
           "segments", "configurations", "scenarios", "serve_test_input")


def pack_profiles(build, data, target, limits=None, *, with_llama=True):
    base = Limits.load(limits)
    half = base.shared_spm_pool_bytes // 2
    if base.private_spad_bytes_per_core != 128 * KIB or half != 512 * KIB:
        raise ValueError("serve-app requires the default 128 KiB / 1 MiB model bundle")
    reduced = Limits(128 * KIB, half, (0, half // 2, half))
    expanded = Limits(256 * KIB, base.shared_spm_pool_bytes, base.shared_spm_lease_sizes_bytes)
    default_models, private_models = build / "serve-models", build / "private-models"
    for root, profile in ((default_models, base), (private_models, expanded)):
        for name in SERVE_MODELS:
            compile_bundle(name, data / name, target, root / name, limits=profile, serve=True,
                           configurations={n: profile.shared_spm_lease_sizes_bytes for n in range(1, 5)})
    plans, assets = [], []
    for name, root, profile in zip(PROFILES, (default_models, default_models, private_models), (base, reduced, expanded), strict=True):
        stage = build / name
        stage.mkdir(parents=True, exist_ok=True)
        limits_file = stage / "resources.json"
        limits_file.write_text(json.dumps(profile.record()))
        pack_assets(stage, root, data, (0, 0), target, limits=limits_file,
                    core_ratio="2:2", pair=DEFAULT_PAIR, serve=True)
        folder = stage / "online"
        plans.append(json.loads((folder / "plan.json").read_text()))
        assets.append(folder)
    merge_profiles(build / "online", target.contract_tag, plans, assets, data=data if with_llama else None, target=target)


def merge_profiles(directory, target_tag, plans, assets, *, data=None, target=None):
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
    limits = {key: max(row[key] for row in definitions) for key in definitions[0]}
    limits["PROFILE_COUNT"] = len(plans)
    limits["SERVE_HAS_LLAMA"] = int(data is not None)
    (directory / "assets.h").write_text("".join(f"#define {k} {v}u\n" for k, v in limits.items())
                                         + f"#define TARGET_CONTRACT_TAG UINT64_C({target_tag:#x})\n")
    write_c_header(directory / "cnpu_contract.h")
    write_header(directory / "cnpu_wire.h")
    write_serve_header(directory / "serve_wire.h", input_sizes)
    assembly, header, rows = [], [], []
    types = ("uint8_t", "uint8_t", "uint8_t", "struct patch_group", "struct binding",
             "struct model", "struct segment", "struct configuration", "struct scenario", "uint8_t")
    weight_blocks = {}
    for i, (plan, folder, defines) in enumerate(zip(plans, assets, definitions, strict=True)):
        names = []
        for symbol, kind in zip(SYMBOLS, types, strict=True):
            name = f"profile_{i}_{symbol}"
            if symbol == "weights":
                digest = plan["packed_sha256"]["weights"]
                if digest in weight_blocks:
                    names.append(weight_blocks[digest])
                    continue
                weight_blocks[digest] = name
            names.append(name)
            header.append(f"extern const {kind} {name}[];\n")
            file = "input.bin" if symbol == "serve_test_input" else f"{symbol}.bin"
            section = ".cnpu.weights" if symbol in ("weights", "programs") else ".rodata.cnpu"
            flags = "a"
            path = json.dumps(str((folder / file).resolve()))
            assembly.append(f'.section {section},"{flags}",@progbits\n.balign 64\n.global {name}\n'
                            f'{name}:\n.incbin {path}\n')
        fields = ("BINDING_COUNT", "CONFIG_COUNT", "SEGMENT_COUNT", "SCENARIO_COUNT",
                  "RELOCATION_BYTES", "OUTPUT_BYTES", "PRIVATE_SPM_BYTES", "SHARED_POOL_BYTES")
        configs = ", ".join(map(str, plan["serve_assets"]["configs"]))
        rows.append("    {" + ", ".join(names + [str(defines[k]) for k in fields])
                    + ", (const unsigned[]){" + configs + "}},\n")
    (directory / "serve_profiles.h").write_text("".join(header) + "const struct experiment_assets profiles[] = {\n"
                                                + "".join(rows) + "};\n")
    (directory / "assets.S").write_text("".join(assembly))
    manifest_data = {"profiles": dict(zip(PROFILES, plans, strict=True)), "vision_timing": True}
    if data is not None:
        from .serve_llama import pack_llama
        manifest_data["llama"] = pack_llama(directory, data / "llama_3_2_1b", target)
    if target is not None:
        manifest_data["membw"] = pack_cases(directory, target)
        with (directory / "assets.S").open("a") as stream:
            stream.write('.section .rodata.cnpu,"a",@progbits\n.balign 64\n.global membw_payloads\n'
                         f'membw_payloads:\n.incbin {json.dumps(str((directory / "membw.bin").resolve()))}\n')
    manifest = json.dumps(manifest_data, indent=2).encode()
    (directory / "plan.json").write_bytes(manifest)
    with (directory / "assets.S").open("a") as stream:
        stream.write(f'.section .rodata.cnpu_plan,"a",@progbits\n.global cnpu_plan\n'
                     f'cnpu_plan:\n.ascii "{app_marker(manifest)}"\n')
