"""Short joint pilot. Start both services in order, or reuse a running fixed service with --reuse-fixed."""
import argparse
import subprocess
import sys
import time
from datetime import datetime

from .concurrency import ROOT, SOCKET, admin, scheduling
from .shape import BUILD, DATA


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reuse-fixed", action="store_true")
    args = parser.parse_args()
    root = ROOT / "results/pilot/joint" / datetime.now().strftime("%Y%m%d-%H%M%S")
    cli = [sys.executable, "-B", "-m", "online.host.serve", "--socket", str(SOCKET)]
    for policy in ("fixed", "adaptive"):
        server = None
        if policy == "adaptive" or not args.reuse_fixed:
            server = subprocess.Popen(cli + ["start", "--build", str(BUILD / policy / "serve"),
                                             "--data", str(DATA), "--config", "configs/serve-vision-storage.json"])
            while not SOCKET.exists():
                if server.poll() is not None:
                    raise RuntimeError("service startup failed")
                time.sleep(1)
        try:
            for profile in ("private-384k", "default"):
                out = root / policy / profile
                out.mkdir(parents=True)
                scheduling(out, profile, "2560")
        finally:
            admin("stop")
            if server:
                server.wait(timeout=60)
            time.sleep(3)


if __name__ == "__main__":
    main()
