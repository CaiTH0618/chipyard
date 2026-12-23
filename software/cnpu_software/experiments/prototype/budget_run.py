"""Use one registered profile per run so Llama cannot select incompatible windows."""
import asyncio
import csv
import json
from statistics import median
import sys
import time
from .coverage import check, chat, output, SOCKET, LLAMA, replay, admin, ROOT
from .multistream import mixed, measure, DEADLINES


def llama(profile):
    out = output("llama-storage", profile)
    status = admin("status")
    assert status["sram_profile"] == profile
    (out / "resources.json").write_text(json.dumps(status["sram_profiles"][profile]))
    admin("config", "set", "--sram-profile", profile, "--hbm-rate", "off")
    times = []
    with (out / "requests.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow("repeat,latency_s,device_cycles,total_cycles,token,reference".split(","))
        for i in range(4):
            time.sleep(0.5)
            e = asyncio.run(replay(SOCKET, [chat()], "fifo", "request", "serial", "2:2", "fixed"))["events"][0]
            r = e["reply"]
            if "result" not in r:
                raise ValueError(r)
            actual, expected, _ = check(LLAMA, r)
            c = r["rocket_cycles"]
            w.writerow([i,e["latency_s"],c["cnpu_dispatch_and_wait"],c["total"],actual,expected])
            f.flush()
            if actual != expected:
                raise ValueError("token mismatch")
            times.append(e["latency_s"])
    print(profile, median(times[1:]), flush=True)
    time.sleep(1)
    mixed("fixed", profile, tuned=True)


def vision(policy, profile, schedulers):
    out = output("budget-joint", policy)
    trace = json.loads((ROOT / "results/coverage/vision-joint/20261221-164308/adaptive/trace.json").read_text())
    (out / "trace.json").write_text(json.dumps(trace, indent=2))
    (out / "resources.json").write_text(json.dumps(admin("status")["sram_profiles"]))
    for scheduler in schedulers:
        case, _, rate = scheduler.partition("@")
        private, _, name = case.partition("/")
        measure(out, trace, private if name else profile, "serial", name or case,
                int(rate or 2560), DEADLINES)


if __name__ == "__main__":
    if sys.argv[1] == "llama":
        llama(sys.argv[2])
    else:
        # A separate timestamp per replay block keeps repeated measurements distinct.
        block = []
        for spec in [*sys.argv[3:], "repeat"]:
            if spec == "repeat":
                vision(sys.argv[1], sys.argv[2], block)
                block = []
            else:
                block.append(spec)
