"""Continuous PointNet and MobileNetV2 inference on a fixed-shape storage service."""
import argparse
import csv
from datetime import datetime

from .concurrency import ROOT, admin


def run(out, rate, iterations, splits, reverse, models=("pointnet", "mobilenet_v2"), *, pool=1024, shared_profile="default"):
    with (out / "models.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow("profile,rate,model,mask,lease_kib,window_cycles,completed,avg_iter_cycles,first_done,last_done,hash_mismatches".split(","))
        cases = [(0, 0)] + [(size, pool - size) for size in splits]
        for left, right in (reversed(cases) if reverse else cases):
            profile = shared_profile if left + right else "private-384k"
            name = f"{profile}-{left}-{right}"
            test = admin("test", "--models", *models, "--core-ratio", "1:3",
                         "--sram-profile", profile, "--quota-kib", str(left), str(right),
                         "--hbm-rate", str(rate), "--warmup", "2", "--iterations", str(iterations),
                         "--case", "pair")
            report = admin("wait", str(test["test_id"]), "--output", str(out / name))
            if report.get("error"):
                raise RuntimeError(report["error"])
            pair = report["result"][1][0]
            with (out / name / "hbm_scenarios.csv").open() as f:
                leases = next(csv.DictReader(f))
            for i in (1, 2):
                model = leases[f"model_{i}"]
                s = pair["streams"][model]
                row = [profile, rate, model, leases[f"mask_{i}"], int(leases[f"lease_bytes_{i}"]) // 1024,
                       pair["window_cycles"], s["completed_iters"], s["avg_iter_cycles"],
                       s["first_done_cycle"], s["last_done_cycle"], s["hash_mismatches"]]
                writer.writerow(row)
                print(row, flush=True)
            stream.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rate", type=int, default=1280)
    parser.add_argument("--iterations", type=int, default=12)
    parser.add_argument("--splits", type=int, nargs="+", choices=[0, 256, 512, 768, 1024], default=[256, 512])
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    out = ROOT / "results/pilot/continuous-storage" / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    run(out, args.rate, args.iterations, args.splits, args.reverse)
