"""Load current model packages for both offline and online use."""
import hashlib
import json

from .backend.program import read_header
from .backend.resources import Limits
from .backend.target import Target

BUNDLE_KIND = "cnpu-model"
PAYLOADS = ("weights.bin", "programs.bin", "relocations.bin")


def program_images(programs, records):
    images = []
    pc = 0
    for record in records:
        end = pc + record["bytes"]
        if record["offset"] != pc or not pc < end <= len(programs):
            raise ValueError("invalid image range")
        image = memoryview(programs)[pc:end]
        read_header(image)
        images.append(image)
        pc = end
    if pc != len(programs):
        raise ValueError("unused program bytes")
    return images


def load_bundle(path, *, expected_target, model=None, source=None):
    manifest = (path / "bundle.json").read_bytes()
    bundle = json.loads(manifest)
    if bundle.get("kind") != BUNDLE_KIND:
        raise ValueError("incompatible CNPU model package; recompile from the source export")
    if model is not None and bundle["model"] != model:
        raise ValueError(f"{model}: wrong model package")
    if source is not None and (bundle["source_manifest_sha256"] !=
                               hashlib.sha256((source / "manifest.json").read_bytes()).hexdigest()):
        raise ValueError("model package and source export do not match")
    physical = Target.from_record(bundle["target"])
    if physical != expected_target:
        raise ValueError("model package targets different CNPU hardware; recompile for the current target")
    limits = Limits.from_bundle(bundle)
    limits.effective_target(physical)
    payloads = {name: (path / name).read_bytes() for name in PAYLOADS}
    for name, data in payloads.items():
        if hashlib.sha256(data).hexdigest() != bundle["sha256"][name]:
            raise ValueError(f"{name}: package checksum mismatch")
    program_images(payloads["programs.bin"], bundle["images"])
    return bundle, payloads, physical, limits, hashlib.sha256(manifest).hexdigest()
