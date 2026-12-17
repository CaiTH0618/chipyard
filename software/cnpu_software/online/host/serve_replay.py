"""Replay a fixed open-loop arrival trace through the resident service."""
import argparse
import asyncio
from collections import Counter
import json
from pathlib import Path
import struct
from time import monotonic

from .serve import GRANULARITIES, POLICIES, admin_socket, call, encode_input


async def replay(socket, events, policy, granularity, vision_execution, core_ratio, rebalance_boundary=None):
    admin = admin_socket(socket)

    async def checked(path, request):
        reply = await call(path, request)
        if reply.get("error") is not None:
            raise ValueError(reply["error"])
        return reply

    status = await checked(admin, {"op": "status", "client_info": True})
    if status["active"] or status["queued"] or status["pending_config"] or status["test_id"] is not None:
        raise ValueError("replay requires an idle service")
    inputs = status["client_info"]
    work, sessions = [], set()
    previous = -1
    for index, event in enumerate(events):
        request = dict(event)
        arrival = request.pop("at_ms")
        op = request["op"]
        if type(arrival) is not int or arrival < 0 or arrival < previous:
            raise ValueError("at_ms must be a nondecreasing nonnegative integer")
        previous = arrival
        if op not in ("infer", "chat", "rebalance"):
            raise ValueError(f"unsupported replay operation: {op}")
        if op == "rebalance" and rebalance_boundary:
            if rebalance_boundary == "fixed":
                continue
            request["boundary"] = rebalance_boundary
        prepared = None
        if op == "chat":
            sessions.add(request["session"])
        if op == "chat" and "tokens" in request:
            tokens, budget = request["tokens"], request["max_tokens"]
            if (not isinstance(tokens, list) or not tokens or type(budget) is not int or budget <= 0
                    or len(tokens) + budget + 1 > 1024
                    or any(type(token) is not int or not 0 <= token < 128256 for token in tokens)):
                raise ValueError("invalid chat tokens or generation budget")
            prepared = (struct.pack(f"<{len(tokens) + 1}I", budget, *tokens), None)
        elif op != "rebalance":
            prepared = await asyncio.to_thread(encode_input, request, inputs)
            if op == "chat":
                prepared = (prepared[0], None)  # Measure transport without detokenization.
        work.append((index, arrival / 1000, request, prepared))
    if not work:
        raise ValueError("empty replay trace")

    for session in sorted(sessions):
        await checked(admin, {"op": "reset", "session": session})
    configured = await checked(admin, {"op": "set", "policy": policy, "granularity": granularity,
                                      "vision_execution": vision_execution, "core_ratio": core_ratio,
                                      "shared_split_kib": "equal"})

    origin = monotonic()

    async def submit(index, arrival, request, prepared):
        await asyncio.sleep(max(0, origin + arrival - monotonic()))
        times = {}
        reply = await call(admin if request["op"] == "rebalance" else socket,
                           request, prepared=prepared, timestamps=times)
        received = monotonic()
        label = request.get("model") or ("llama_3_2_1b" if request["op"] == "chat" else None)
        return {"event": index, "request": request, "model": label, "arrival_s": arrival,
                **{f"{key}_s": stamp - origin for key, stamp in times.items()},
                "send_lag_s": times["sent"] - origin - arrival,
                "received_s": received - origin, "latency_s": received - times["sent"], "reply": reply}

    rows = await asyncio.gather(*(submit(*item) for item in work))
    completed = Counter({row["model"]: 0 for row in rows if row["model"]})
    completed.update(row["model"] for row in rows if row["model"] and "result" in row["reply"])
    duration = max((row["received_s"] for row in rows if row["model"]), default=0)
    return {"run_id": status["run_id"], "configuration": configured["result"], "duration_s": duration,
            "rebalance_boundary": rebalance_boundary,
            "completed": sum(completed.values()),
            "requests_per_second": sum(completed.values()) / duration if duration else None,
            "models": {name: {"completed": count, "requests_per_second": count / duration}
                       for name, count in completed.items()}, "events": rows}


def compare_latency(result, baseline):
    for key in ("sram_profile", "hbm_rate"):
        if result["configuration"].get(key) != baseline["configuration"].get(key):
            raise ValueError(f"baseline uses a different {key}")
    previous = {row["event"]: row for row in baseline["events"] if row["model"]}
    current = {row["event"]: row for row in result["events"] if row["model"]}
    if current.keys() != previous.keys() or any(
            (row["arrival_s"], row["request"]) != (previous[index]["arrival_s"], previous[index]["request"])
            for index, row in current.items()):
        raise ValueError("baseline uses a different inference trace")
    for index, row in current.items():
        reference = previous[index]
        if "result" in row["reply"] and "result" in reference["reply"]:
            row["latency_ratio_vs_baseline"] = row["latency_s"] / reference["latency_s"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", type=Path, default=Path("cnpu-serve.sock"))
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, help="compare request latency against this replay report")
    parser.add_argument("--policy", choices=POLICIES, default="sjf")
    parser.add_argument("--granularity", choices=GRANULARITIES, default="request")
    parser.add_argument("--vision-execution", choices=("serial", "dual"), default="dual")
    parser.add_argument("--core-ratio", choices=("1:3", "2:2", "3:1"), default="2:2")
    parser.add_argument("--rebalance-boundary", choices=("fixed", "request", "subgraph"))
    args = parser.parse_args()
    try:
        result = asyncio.run(replay(args.socket, json.loads(args.trace.read_text()), args.policy,
                                    args.granularity, args.vision_execution, args.core_ratio,
                                    args.rebalance_boundary))
        if args.baseline:
            compare_latency(result, json.loads(args.baseline.read_text()))
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.exit(1, f"replay: {error}\n")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    return int(any("error" in row["reply"] for row in result["events"]))


if __name__ == "__main__":
    raise SystemExit(main())
