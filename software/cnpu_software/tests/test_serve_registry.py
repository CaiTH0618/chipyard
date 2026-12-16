import json
import struct
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from online.host.serve_assets import prepare_registry, REGISTRY_SIZE, SYMBOLS


class StartupRegistry(unittest.TestCase):
    def test_registration_and_cost_follow_model_id(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for name in SYMBOLS:
                (root / f"{name}.bin").write_bytes(name.encode())
            (root / "membw.bin").write_bytes(b"benchmark")
            assets = {"input_sizes": [64, 128], "configs": [0, 1],
                      "defines": dict(BINDING_COUNT=1, CONFIG_COUNT=2, SEGMENT_COUNT=1,
                                      PRIVATE_SPM_BYTES=131072, SHARED_POOL_BYTES=1048576)}
            profile = {"models": [{"name": "pointnet"}, {"name": "resnet50"}],
                       "serve_assets": assets, "packed_sha256": {}}
            (root/"plan.json").write_text(json.dumps({"profiles":{"default":profile}, "target":42,
                                                    "asset_dirs":[str(root)]}))
            model = {"id":"resnet50", "profiles":["default"], "cost":45}
            plan, wire, files, size = prepare_registry(root, {"models":[model]})
            self.assertEqual(list(plan["registered"]), ["resnet50"])
            self.assertEqual(len(wire), REGISTRY_SIZE)
            self.assertEqual(struct.unpack_from("<2Q2I", wire), (42, size, 1, 2))
            self.assertEqual(struct.unpack_from("<8I", wire, 24), (0, 0, 0, 0, 128, 45, 1, 0))
            self.assertTrue(all(offset % 64 == 0 for offset, *_ in files))
            with self.assertRaisesRegex(ValueError, "duplicate"):
                prepare_registry(root, {"models":[model, model]})
            with self.assertRaisesRegex(ValueError, "invalid profile"):
                prepare_registry(root, {"models":[model | {"profiles":["missing"]}]})
