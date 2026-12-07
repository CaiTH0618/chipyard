"""Stage ViT images, invoke CFOS, or check saved logits against TorchVision."""
from pathlib import Path
import sys

from layout import pack_patches

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vcu128_cnpu_resnet50"))
from host_resnet50 import main

if __name__ == "__main__":
    main(pack_patches)
