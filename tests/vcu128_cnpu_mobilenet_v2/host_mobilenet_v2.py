"""Stage selected samples, invoke CFOS, or verify a saved result."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vcu128_cnpu_resnet50"))
from host_resnet50 import main

if __name__ == "__main__":
    main()
