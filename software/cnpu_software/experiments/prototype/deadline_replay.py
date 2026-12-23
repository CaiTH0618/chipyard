"""Fixed arrivals and relative deadlines for the near-capacity vision workload."""
import json
import sys

from .budget_assets import BALANCED
from .coverage import output
from .multistream import VIT, RES, MOB, PN, event, measure

PRIVATE = "private-384k"
LIMITS = {PN: 4, MOB: 9, RES: 30, VIT: 25}
WAVE = [(0, VIT), (1400, PN), (10000, RES), (14000, MOB),
        (18000, PN), (22000, MOB), (25000, PN)]
TRACE = [event(38000*i + offset, model) for i in range(3) for offset,model in WAVE]


def run(shape, cases):
    out = output("deadline-replay", shape)
    (out / "trace.json").write_text(json.dumps(TRACE, indent=2))
    (out / "deadlines.json").write_text(json.dumps(LIMITS, indent=2))
    for spec in cases:
        memory, policy = spec.split("/")
        measure(out, TRACE, {"pool": BALANCED, "private": PRIVATE}[memory], "serial", policy, 1280, LIMITS)


if __name__ == "__main__":
    cases = []
    for case in [*sys.argv[2:], "repeat"]:
        if case == "repeat":
            run(sys.argv[1], cases)
            cases = []
        else:
            cases.append(case)
