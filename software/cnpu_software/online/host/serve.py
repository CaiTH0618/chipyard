"""Local window proxy and client for the Rocket CNPU service."""
import argparse
import asyncio
import base64
from collections import deque
from contextlib import ExitStack
from dataclasses import dataclass
from functools import partial
from hashlib import sha256
import json
import os
from pathlib import Path
import struct
import sys
from time import monotonic

from benchmarks.mem_bw.assets import REPORT as MEMBW_REPORT, report_row
from offline.backend.target import Target
from offline.models import MODELS, export
from .runner import CFOS, RATIOS
from .serve_assets import OFFER, prepare_registry
from .serve_profiles import pack_profiles, write_runtime
from .serve_tests import llama_results, prepare_llama, prepare_vision, vision_results
from .wire import (ONLINE_COMMAND, ONLINE_RESULT, REQUEST_SLOTS, SERVE_BW_REPORT, SERVE_CHAT,
                   SERVE_INFER, SERVE_INHERIT, SERVE_MAGIC, SERVE_MAIL, SERVE_MESSAGE, SERVE_RESET,
                   SERVE_REBALANCE, SERVE_SET, SERVE_STATE, SERVE_STOP, SERVE_TEST,
                   SERVE_CANCELLED, SERVE_INPUT_TIMEOUT, SERVE_INPUT_FAILED, TEST_CANCEL_OFFSET)

BUFFER_BYTES = 1 << 20
LOCAL_LIMIT = 8 << 20
WORD = struct.Struct("<I")
POLICIES = ("fifo", "sjf", "preempt")
GRANULARITIES = {"request": 0, "coarse": 4, "subgraph": 1}
GRANULARITY_NAMES = {value: name for name, value in GRANULARITIES.items()}
LLAMA_TIMING = struct.Struct("<4Q")
LLAMA_SUBGRAPH_TIMING = struct.Struct("<5Q")
VISION_TIMING = struct.Struct("<3Q")
VISION_SCHEDULING = struct.Struct("<4Q")
OPS = {"infer": SERVE_INFER, "chat": SERVE_CHAT, "test": SERVE_TEST, "set": SERVE_SET,
       "reset": SERVE_RESET, "stop": SERVE_STOP, "rebalance": SERVE_REBALANCE}


USER_OPS = {"infer", "chat"}
ADMIN_OPS = (OPS.keys() - USER_OPS) | {"status", "wait", "cancel"}
TERMINAL = {SERVE_CANCELLED: ("cancelled", "request cancelled"),
            SERVE_INPUT_TIMEOUT: ("failed", "timed out waiting for input"),
             SERVE_INPUT_FAILED: ("failed", "input preparation failed")}


def vision_lease(encoded):
    return {"mask": encoded & 15, "offset_bytes": (encoded & 0xffffffff) >> 4, "bytes": encoded >> 32}


@dataclass
class Pending:
    id: int
    request: dict
    future: asyncio.Future
    received: float
    payload: bytes | None
    sent: bool = False
    published: float = 0
    test_plan: dict | None = None
    terminal: int = 0
    terminal_sent: bool = False
    test_cancel_sent: bool = False
    input_error: str | None = None
    test_config: dict | None = None


class Board:
    def __init__(self, channel, data, plan, checkpoint):
        self.channel, self.plan = channel, plan
        self.profiles = list(plan["profiles"])
        self.models = {row["name"]: row for row in plan["profiles"][self.profiles[0]]["models"]}
        self.model_ids = {name: i for i, name in enumerate(self.models)}
        self.models = {name: val for name, val in self.models.items() if name in plan["registered"]}
        self.client_info = {"data": str(data.resolve()), "checkpoint": str(checkpoint.resolve()),
                            "models": self.models, "llama": plan.get("llama")}
        hello = SERVE_MESSAGE.unpack(channel.receive(SERVE_MESSAGE.size))
        if hello != (SERVE_MAGIC, 0, 0, 0, SERVE_MAIL.size):
            raise RuntimeError("invalid Rocket service protocol")
        (self.base, self.state_address, self.ack_address, self.stride,
         self.output, maximum, self.max_output) = SERVE_MAIL.unpack(channel.receive(SERVE_MAIL.size))
        self.max_rate = None if maximum == SERVE_INHERIT else maximum
        self.dma = channel.session.board
        self.snapshot = {}
        self.pause_started = None
        self.last_hbm = None
        self.refresh()

    def refresh(self):
        raw = SERVE_STATE.unpack(self.dma.read(self.state_address, SERVE_STATE.size))
        pause, rate, profile, version, policy, dual, masks, split, a, b, queued, test, test_profile, test_rate, granularity = raw
        masks = [masks & 15, masks >> 4]
        self.snapshot = {
            "run_id": self.channel.run, "max_hbm_rate": self.max_rate, "hbm_rate": rate,
            "models": [*self.models, *(("llama_3_2_1b",) if self.plan.get("llama") else ())],
            "sram_profile": self.profiles[profile], "config_version": version,
            "model_profiles": {name: row["profiles"] for name, row in self.plan["registered"].items()},
            "policy": POLICIES[policy], "vision_execution": ("serial", "dual")[dual],
            "granularity": GRANULARITY_NAMES[granularity],
            "core_masks": masks, "core_ratio": ":".join(str(mask.bit_count()) for mask in masks),
            "shared_split_kib": "equal" if split == SERVE_INHERIT else split // 1024,
            "active": [{"id": key, "context": i} for i, key in enumerate((a, b)) if key],
            "queued": queued, "test_id": test or None,
            "test_config": {"sram_profile": self.profiles[test_profile], "hbm_rate": test_rate} if test else None,
            "sram_profiles": {name: profile["resources"] for name, profile in self.plan["profiles"].items()},
        }
        return pause

    def header(self, address, item):
        request = item.request
        op = request["op"]
        model = self.model_ids[request["model"]] if op == "infer" else request.get("session", 0)
        if op == "test":
            model = {"vision": 0, "hbm": 1, "llama": 2}[request.get("kind", "vision")]
        masks = request.get("core_masks")
        if request.get("core_ratio"):
            masks = RATIOS[request["core_ratio"]]
        packed_masks = masks[0] | masks[1] << 4 if masks else SERVE_INHERIT
        split = request.get("shared_split_kib")
        split = SERVE_INHERIT if split is None else SERVE_INHERIT - 1 if split == "equal" else 1024 * split
        profile, rate, policy, dual = (request.get(key) for key in
                                      ("sram_profile", "hbm_rate", "policy", "vision_execution"))
        granularity = request.get("boundary", "subgraph") if op == "rebalance" else request.get("granularity")
        fields = ONLINE_COMMAND.pack(item.id, 0, OPS[op], model, 0,
                                     SERVE_INHERIT if profile is None else self.profiles.index(profile),
                                     SERVE_INHERIT if rate is None else rate,
                                     SERVE_INHERIT if policy is None else POLICIES.index(policy),
                                     SERVE_INHERIT if dual is None else ("serial", "dual").index(dual),
                                     packed_masks, split, GRANULARITIES.get(granularity, SERVE_INHERIT), item.terminal)
        self.dma.write(address + WORD.size, fields[WORD.size:])
        self.dma.write(address, fields[:WORD.size])

    def cycle(self, pending, slots):
        if self.pause_started is not None:
            pause = self.snapshot["test_id"]
            test = next((item for item in slots.values() if item.id == pause), None)
            if test is not None:
                test.test_config = self.snapshot["test_config"]
                if test.terminal == SERVE_CANCELLED and not test.test_cancel_sent:
                    self.channel.session.write(TEST_CANCEL_OFFSET, WORD.pack(pause))
                    test.test_cancel_sent = True
            # Only poll the CFOS BRAM mailbox during measurement.
            try:
                ready = self.channel.request(timeout=0)
            except TimeoutError:
                if monotonic() - self.pause_started > self.channel.timeout:
                    raise TimeoutError(f"Rocket test {pause} did not finish")
                return []
            if ready is None or WORD.unpack(self.channel.receive(WORD.size))[0] != pause:
                raise RuntimeError("invalid test transport resume")
            self.pause_started = None
        pause = self.refresh()
        completed = []
        for index, item in list(slots.items()):
            address = self.base + index * self.stride
            if WORD.unpack(self.dma.read(address + 64, WORD.size))[0] == item.id:
                raw = ONLINE_RESULT.unpack(self.dma.read(address + 64, ONLINE_RESULT.size))
                identifier, status, count, context, order, transitions, started, done, ready, dispatched, paused = raw
                if identifier != item.id or count > self.max_output:
                    raise RuntimeError("invalid Rocket result")
                payload = self.dma.read(address + self.output, count) if count else b""
                try:
                    reply = self.decode(item, status, payload, context, order, started, done)
                except (ValueError, RuntimeError, struct.error) as error:
                    if item.request["op"] != "test":
                        raise
                    reply = {"id": item.id, "dispatch_order": order, "error": str(error)}
                if transitions & 0xffff:
                    reply["subgraph_transitions"] = transitions & 0xffff
                    if item.request["op"] == "chat":
                        reply["last_yield_after_subgraph"] = transitions >> 16
                if transitions >> 16 and item.request["op"] == "infer":
                    reply["core_masks_used"] = [mask for mask in range(1, 16) if transitions & (1 << (16 + mask))]
                if item.request["op"] in ("infer", "chat", "rebalance"):
                    reply["scheduling"] = {"ready_cycle": ready or None, "dispatched_cycle": dispatched or None,
                                           "done_cycle": done, "paused_cycles": paused,
                                           "queue_cycles": dispatched - ready if dispatched and ready else None,
                                           "dispatched_to_done_cycles": done - dispatched if dispatched else None}
                completed.append((item, reply))
                del slots[index]
            elif not pause and monotonic() - item.published > self.channel.timeout:
                raise TimeoutError(f"Rocket request {item.id} did not complete")
        if any(item.request["op"] == "stop" for item, _ in completed):
            if self.channel.finish():
                raise RuntimeError("CFOS service exited with an error")
            return completed
        if pause:
            # Deliver prior terminal results before granting exclusive HBM access.
            self.dma.write(self.ack_address, WORD.pack(pause))
            self.pause_started = monotonic()
            return completed
        for index in range(REQUEST_SLOTS):
            if index not in slots and pending:
                item = pending.popleft()
                item.published = monotonic()
                slots[index] = item
                self.header(self.base + index * self.stride, item)
        for index, item in slots.items():
            address = self.base + index * self.stride
            if item.terminal:
                if not item.terminal_sent:
                    self.dma.write(address + ONLINE_COMMAND.size - WORD.size, WORD.pack(item.terminal))
                    item.terminal_sent = True
                continue
            if item.sent or item.payload is None:
                continue
            if item.payload:
                self.dma.write(address + 128, item.payload)
            self.dma.write(address + 16, WORD.pack(len(item.payload)))
            self.dma.write(address + 4, WORD.pack(item.id))
            item.sent = True
        return completed

    def decode(self, item, status, payload, context, order, started, done):
        reply = {"id": item.id, "dispatch_order": order}
        if status & 0x20000 and item.request["op"] == "set":
            missing = [name for name, i in self.model_ids.items() if status & (1 << i)]
            if status & (1 << 16):
                missing.append("llama_3_2_1b")
            return reply | {"error": "models lack programs for requested SRAM profile", "missing_models": missing}
        if status:
            state, error = TERMINAL.get(status, ("failed", f"Rocket rejected request with status {status}"))
            reply |= {"state": state, "error": error}
            if item.request["op"] == "test" and len(payload) == SERVE_BW_REPORT.size:
                _, restored, profile, previous, *_ = SERVE_BW_REPORT.unpack(payload)
                reply["restored_config"] = {"sram_profile": self.profiles[previous], "hbm_rate": restored}
                if item.test_config is not None:
                    reply["test_config"] = {"sram_profile": self.profiles[profile],
                                            "hbm_rate": item.test_config["hbm_rate"]}
            return reply
        request = item.request
        match request["op"]:
            case "infer":
                if self.plan.get("vision_timing"):
                    model = self.models[request["model"]]
                    logits_bytes = model["output_cols"] * 2
                    if len(payload) != logits_bytes + VISION_TIMING.size + VISION_SCHEDULING.size:
                        raise RuntimeError("invalid Rocket vision result")
                    bind, device, longest = VISION_TIMING.unpack_from(payload, logits_bytes)
                    first, last, changes, boundary = VISION_SCHEDULING.unpack_from(payload, logits_bytes + VISION_TIMING.size)
                    reply["leases"] = {"first": vision_lease(first), "last": vision_lease(last), "changes": changes}
                    if boundary:
                        reply["last_yield_after_subgraph"] = boundary
                    payload = payload[:logits_bytes]
                    reply["rocket_cycles"] = {"relocation": bind, "cnpu": device, "longest_subgraph": longest}
                value = {"model": request["model"], "sample": request.get("sample"), "context": context,
                         "logits_fp16_hex": payload.hex(), "device_started_cycle": started, "device_done_cycle": done}
            case "chat":
                timing = (self.plan.get("llama") or {}).get("timing")
                if timing:
                    fmt = LLAMA_SUBGRAPH_TIMING if timing == "subgraph" else LLAMA_TIMING
                    if len(payload) < 8 + fmt.size or len(payload) % WORD.size:
                        raise RuntimeError("invalid Rocket Llama result")
                    total, relocate, prepare, device, *longest = fmt.unpack_from(payload, len(payload) - fmt.size)
                    payload = payload[:-fmt.size]
                    reply["rocket_cycles"] = {"total": total, "relocation": relocate,
                                              "preparation": prepare, "cnpu_dispatch_and_wait": device}
                    if longest:
                        reply["rocket_cycles"]["longest_subgraph"] = longest[0]
                before, after, *tokens = struct.unpack(f"<{len(payload) // 4}I", payload)
                value = {"session": request["session"], "tokens": tokens, "prefix_before": before, "prefix_after": after}
            case "reset":
                value = {"session": request["session"], "prefix_after": 0}
            case "stop":
                value = {"stopped": True}
            case "set" | "rebalance":
                _, rate, profile, version, policy, dual, masks, split, *_, granularity = SERVE_STATE.unpack(payload)
                value = {"hbm_rate": rate, "sram_profile": self.profiles[profile], "config_version": version,
                         "policy": POLICIES[policy], "vision_execution": ("serial", "dual")[dual],
                         "granularity": GRANULARITY_NAMES[granularity],
                         "core_masks": [masks & 15, masks >> 4],
                         "shared_split_kib": "equal" if split == SERVE_INHERIT else split // 1024}
            case "test":
                rate, restored, profile, previous, cycles, read, write, rlimited, wlimited = SERVE_BW_REPORT.unpack_from(payload)
                name = self.profiles[profile]
                plan = self.plan["profiles"][name]
                data = payload[SERVE_BW_REPORT.size:]
                if request.get("kind") == "hbm":
                    header = struct.Struct("<2I5Q")
                    stride = header.size + MEMBW_REPORT.size
                    if len(data) != stride * len(item.test_plan["rates"]):
                        raise ValueError("incorrect HBM report size")
                    cases = []
                    for i, expected in enumerate(item.test_plan["rates"]):
                        offset = i * stride
                        cap, _, *stats = header.unpack_from(data, offset)
                        if cap != expected:
                            raise ValueError("unexpected HBM rate in board report")
                        values = report_row(stats, data[offset + header.size:offset + stride],
                                            item.test_plan["case"], item.test_plan, cap)
                        cases.append({"hbm_rate": cap, **values})
                    report = {"case": request["case"]}
                elif request.get("kind") == "llama":
                    report, cases = {"kind": "llama"}, llama_results(item.test_plan, data)
                else:
                    report, cases = vision_results(item.test_plan, data, rate, self.max_rate is not None)
                report["sram"] = {"profile": name, "restored_profile": self.profiles[previous], **plan["resources"]}
                report["hbm"] = {"supported": self.max_rate is not None, "rate": rate, "restored_rate": restored,
                                 "scope": "full_experiment_plan", "bus_cycles": cycles, "read_bytes": read,
                                 "write_bytes": write, "read_limited_cycles": rlimited, "write_limited_cycles": wlimited,
                                 "observed_bytes_per_kcycle": (read + write) * 1000 / cycles if cycles else None}
                if request.get("kind") == "hbm":
                    report["hbm"] = {"scope": "per_case", "restored_rate": restored}
                elif request.get("kind") != "llama":
                    report["hbm"]["scope"] = "sum_of_scenarios"
                if request.get("kind") == "hbm":
                    last = cases[-1]
                    self.last_hbm = {"test_id": item.id, "scope": "last_sweep_case",
                                     "rate": last["hbm_rate"], "bus_cycles": last["mbus_cycles"],
                                     "read_bytes": last["read_bytes"], "write_bytes": last["write_bytes"],
                                     "observed_bytes_per_kcycle": last["axi_b_per_kcycle"]}
                elif cycles:
                    self.last_hbm = {"test_id": item.id, **report["hbm"]}
                report["request"] = {key: val for key, val in request.items() if key != "op" and val is not None}
                value = (report, cases)
        return reply | {"result": value, "elapsed_seconds": monotonic() - item.received}


class Service:
    def __init__(self, board, input_timeout=30):
        self.board, self.input_timeout = board, input_timeout
        self.pending = deque()
        self.slots = {}
        self.inflight = {}
        self.tests = {}
        self.preparing = set()
        self.next_id = 0
        self.closing = False
        self.stop_replied = asyncio.Event()
        self.error = None

    def register(self, request):
        op = request["op"]
        if op not in OPS:
            raise ValueError("unknown operation")
        if self.closing or self.error or len(self.inflight) >= 32:
            raise ValueError(self.error or "service is busy or stopping")
        if op == "test" and request.get("kind", "vision") not in ("vision", "hbm", "llama"):
            raise ValueError("unknown test kind")
        if op == "infer" and request["model"] not in self.board.models:
            raise ValueError("unknown model")
        if op in ("chat", "reset") and (type(request["session"]) is not int or not 0 <= request["session"] < 2):
            raise ValueError("invalid session")
        if request.get("sram_profile") not in (None, *self.board.profiles):
            raise ValueError("unknown SRAM profile")
        for key, choices in (("policy", POLICIES), ("vision_execution", ("serial", "dual")),
                             ("granularity", GRANULARITIES), ("boundary", ("request", "subgraph")),
                             ("core_ratio", RATIOS)):
            if request.get(key) is not None and request[key] not in choices:
                raise ValueError(f"unknown {key}")
        masks = request.get("core_masks")
        if masks is not None and (not isinstance(masks, list) or len(masks) != 2
                                  or any(type(mask) is not int or not 0 < mask < 16 for mask in masks)
                                  or request.get("core_ratio") is not None or masks[0] & masks[1]):
            raise ValueError("specify two disjoint Quad core masks or a core ratio")
        for key, limit in (("hbm_rate", SERVE_INHERIT), ("shared_split_kib", 4097)):
            val = request.get(key)
            if val is not None and (key != "shared_split_kib" or val != "equal") and (
                    type(val) is not int or not 0 <= val < limit):
                raise ValueError(f"invalid {key}")
        self.next_id += 1
        item = Pending(self.next_id, request, asyncio.get_running_loop().create_future(), monotonic(),
                       None if op in ("infer", "chat", "test") else b"")
        self.inflight[item.id] = item
        self.pending.append(item)
        if op == "test":
            self.tests[item.id] = item
        self.closing = op == "stop"
        return item

    async def run(self):
        try:
            while True:
                # A single transport owner performs each board cycle.
                for item, reply in await asyncio.to_thread(self.board.cycle, self.pending, self.slots):
                    self.inflight.pop(item.id)
                    if item.input_error and reply.get("state") == "failed":
                        reply["error"] = item.input_error
                    item.future.set_result(reply)
                    if item.id in self.tests:
                        finished = [key for key, test in self.tests.items() if test.future.done()]
                        for key in finished[:-32]:
                            self.tests.pop(key)
                    if item.request["op"] == "stop":
                        return
                await asyncio.sleep(.002)
        except (ValueError, RuntimeError, OSError, TimeoutError) as error:
            self.error = str(error)
            for item in self.inflight.values():
                if not item.future.done():
                    item.future.set_result({"id": item.id, "error": self.error})

    def test_status(self, item, snapshot):
        active = snapshot.get("test_id") == item.id
        state = "running" if active else "queued"
        config = {key: item.request[key] for key in
                  ("sram_profile", "hbm_rate", "core_ratio", "core_masks", "quota_kib")
                  if item.request.get(key) is not None}
        if active:
            config.update(snapshot["test_config"])
        if item.request.get("kind") == "hbm" and item.test_plan:
            config["hbm_rates"] = item.test_plan["rates"]
        if item.future.done():
            result = item.future.result()
            config.update(result.get("test_config", {}))
            state = result.get("state", "failed" if "error" in result else "completed")
            if "result" in result:
                report = result["result"][0]
                config.update(sram_profile=report["sram"]["profile"])
                if "rate" in report["hbm"]:
                    config["hbm_rate"] = report["hbm"]["rate"]
        return {"id": item.id, "state": state, "config": config,
                "cancelling": item.terminal == SERVE_CANCELLED and not item.future.done()}

    def status(self, test_id):
        snapshot = self.board.snapshot
        if test_id is not None:
            return self.test_status(self.tests[test_id], snapshot)
        return snapshot | {"error": self.error, "last_hbm": self.board.last_hbm,
                           "tests": [self.test_status(item, snapshot) for item in self.tests.values()],
                           "pending_config": [
                               {"id": item.id, **{key: value for key, value in item.request.items() if key != "op"}}
                               for item in self.inflight.values() if item.request["op"] in ("set", "rebalance")]}

    def cancel(self, identifier):
        item = self.inflight.get(identifier)
        if item is None or item.request["op"] not in {"infer", "chat", "test"}:
            raise ValueError("no cancellable request with this ID")
        if any(row["id"] == identifier for row in self.board.snapshot.get("active", ())):
            raise ValueError("online request is already running")
        if item.terminal and item.terminal != SERVE_CANCELLED:
            raise ValueError("request is already terminating")
        item.terminal = SERVE_CANCELLED
        return {"id": identifier, "cancelling": True}

    async def test_input(self, request):
        profile = self.board.plan["profiles"][request["sram_profile"]]
        if request.get("kind") == "hbm":
            plan = self.board.plan["membw"][request["case"]].copy()
            plan["rates"] = request.get("rates") or plan["rates"]
            if self.board.max_rate is None or not 1 <= len(plan["rates"]) <= 32 or any(
                    type(rate) is not int or not 0 <= rate <= self.board.max_rate for rate in plan["rates"]):
                raise ValueError("invalid HBM rates")
            payload = struct.pack(f"<{len(plan['rates']) + 1}I", plan["id"], *plan["rates"])
            plan["output_bytes"] = len(plan["rates"]) * (48 + MEMBW_REPORT.size)
        elif request.get("kind") == "llama":
            info = self.board.client_info
            llama = self.board.plan["registered"].get("llama_3_2_1b")
            if not llama or request["sram_profile"] not in llama["profiles"]:
                raise ValueError("Llama lacks test programs for the requested SRAM profile")
            payload, plan = await asyncio.to_thread(prepare_llama, request["scenario"],
                                                    Path(info["data"]), Path(info["checkpoint"]),
                                                    info["llama"])
        else:
            chosen = request.get("models") or list(self.board.models)[:2]
            if not chosen or any(name not in self.board.models or request["sram_profile"] not in
                                 self.board.plan["registered"][name]["profiles"] for name in chosen):
                raise ValueError("test models lack programs for the requested SRAM profile")
            request["models"] = chosen
            payload, plan = await asyncio.to_thread(prepare_vision, request, profile,
                                                    Path(self.board.client_info["data"]))
        reply_bytes = plan["output_bytes"] + plan.get("case_hbm_bytes", 0) + SERVE_BW_REPORT.size
        if len(payload) > self.board.output - 128 or reply_bytes > self.board.max_output:
            raise ValueError("test exceeds board transport capacity")
        return payload, plan

    async def receive_input(self, item, reader, writer):
        try:
            async with asyncio.timeout(max(0, item.received + self.input_timeout - monotonic())):
                if item.request["op"] == "test":
                    payload, item.test_plan = await self.test_input(item.request)
                else:
                    writer.write(json.dumps({"prepare": self.board.client_info, "id": item.id}).encode() + b"\n")
                    await writer.drain()
                    line = await reader.readline()
                    if not line:
                        raise ValueError("window disconnected before sending input")
                    payload = base64.b64decode(line.strip(), validate=True)
                    if not payload or len(payload) > self.board.output - 128:
                        raise ValueError("invalid input length")
                if not item.terminal:
                    item.payload = payload
        except TimeoutError:
            if not item.terminal:
                item.terminal = SERVE_INPUT_TIMEOUT
        except (ValueError, KeyError, TypeError, RuntimeError, OSError, struct.error) as error:
            if not item.terminal:
                item.input_error = str(error)
                item.terminal = SERVE_INPUT_FAILED

    async def client(self, reader, writer, admin=False):
        item = None
        try:
            request = json.loads(await asyncio.wait_for(reader.readline(), self.input_timeout))
            if not isinstance(request, dict):
                raise ValueError("expected a request object")
            op = request["op"]
            if op not in (ADMIN_OPS if admin else USER_OPS):
                raise ValueError("operation is not allowed on this socket")
            if op == "status":
                reply = self.status(request.get("test"))
                if request.get("client_info") and request.get("test") is None:
                    reply = reply | {"client_info": self.board.client_info}
            elif op == "cancel":
                reply = self.cancel(request["id"])
            elif op == "wait":
                reply = await asyncio.shield(self.tests[request["id"]].future)
            else:
                if op == "test":
                    request["sram_profile"] = request.get("sram_profile") or "default"
                item = self.register(request)
                if op == "test":
                    task = asyncio.create_task(self.receive_input(item, reader, writer))
                    self.preparing.add(task)
                    task.add_done_callback(self.preparing.discard)
                    reply = {"test_id": item.id}
                else:
                    if item.payload is None:
                        input_task = asyncio.create_task(self.receive_input(item, reader, writer))
                        try:
                            await asyncio.wait((input_task, item.future), return_when=asyncio.FIRST_COMPLETED)
                        finally:
                            if not input_task.done():
                                input_task.cancel()
                    reply = await asyncio.shield(item.future)
        except (ValueError, KeyError, TypeError, OSError) as error:
            reply = {"error": str(error) if not isinstance(error, KeyError) else f"unknown key or ID {error}"}
        try:
            writer.write(json.dumps(reply).encode() + b"\n")
            await writer.drain()
        except ConnectionError:
            pass
        finally:
            writer.close()
            if item and item.request["op"] == "stop":
                self.stop_replied.set()


def admin_socket(path):
    return path.with_name(path.stem + ".admin" + path.suffix)


async def listen(service, path, user_gid=None):
    paths = (path, admin_socket(path))
    servers = []
    mode = os.umask(0o177)
    try:
        for index, endpoint in enumerate(paths):
            server = await asyncio.start_unix_server(partial(service.client, admin=bool(index)),
                                                     endpoint, limit=LOCAL_LIMIT)
            servers.append(server)
            if index == 0 and user_gid is not None:
                os.chown(endpoint, -1, user_gid)
                endpoint.chmod(0o660)
    except BaseException:
        for endpoint, server in zip(paths, servers):
            server.close()
            await server.wait_closed()
            endpoint.unlink(missing_ok=True)
        raise
    finally:
        os.umask(mode)
    try:
        await service.run()
        if service.closing and not service.error:
            await service.stop_replied.wait()
    finally:
        for endpoint, server in zip(paths, servers):
            server.close()
            await server.wait_closed()
            endpoint.unlink(missing_ok=True)
    if service.error:
        raise RuntimeError(service.error)


def start(args):
    if not 0 < args.input_timeout < float("inf"):
        raise ValueError("input timeout must be positive and finite")
    for endpoint in (args.socket, admin_socket(args.socket)):
        if endpoint.exists() or endpoint.is_symlink():
            raise ValueError(f"socket path already exists: {endpoint}")
    assets = args.build / "online"
    elf = assets / "app.elf"
    config = json.loads(args.config.read_text())
    plan, descriptor, files, size = prepare_registry(assets, config)
    sys.path.insert(0, str(CFOS))
    from cfos import Session
    from console import open_console
    from elf_load import parse
    from platform_layout import DEFAULT, Layout
    from xdma import XDMA

    layout = Layout.read(DEFAULT)
    with ExitStack() as stack, elf.open("rb") as stream:
        image = parse(stream, layout)
        session = Session(XDMA(stack, args.device), layout)
        with open_console(session, stream, image, BUFFER_BYTES, args.timeout) as channel:
            magic, base, capacity = OFFER.unpack(channel.receive(OFFER.size))
            if magic != SERVE_MAGIC or size > capacity:
                channel.finish()
                raise ValueError("startup assets do not fit the Rocket service arena")
            try:
                for offset, length, path, expected in files:
                    digest = sha256()
                    with path.open("rb") as asset:
                        for start in range(0, length, 1 << 20):
                            chunk = asset.read(min(1 << 20, length - start))
                            if not chunk:
                                raise ValueError(f"asset shrank while uploading: {path}")
                            digest.update(chunk)
                            session.board.write(base + offset + start, chunk)
                    if digest.hexdigest() != expected:
                        raise ValueError(f"asset changed while uploading: {path}")
            except (ValueError, OSError):
                channel.finish()
                raise
            channel.send(descriptor)
            board = Board(channel, args.data, plan, args.checkpoint)
            asyncio.run(listen(Service(board, args.input_timeout), args.socket, args.user_gid))


def pack(args):
    target = Target.load(args.target)
    pack_profiles(args.build, args.data, target, args.limits, shape_policy=args.shape_policy)


def encode_input(request, info):
    source = Path(info["data"])
    if request["op"] == "infer":
        model = request["model"]
        adapter = MODELS[model]
        folder = source / model
        raw = export.read_sample(folder, adapter.read_manifest(folder), "inputs", request["sample"])
        return export.pack_input(adapter, raw, info["models"][model]["serve_input"]), None
    if info["llama"] is None:
        raise ValueError("Llama is unavailable")
    from .serve_llama import TextInput
    text = TextInput(source / "llama_3_2_1b", Path(info["checkpoint"]), info["llama"])
    tokens = text.tokenizer.encode(request["text"], add_special_tokens=False)
    return struct.pack(f"<{len(tokens) + 1}I", request["max_tokens"], *tokens), text.tokenizer


async def call(path, request, *, prepared=None, timestamps=None):
    reader, writer = await asyncio.open_unix_connection(path, limit=LOCAL_LIMIT)
    try:
        sent = dict(request)
        sent.pop("text", None)
        sent.pop("max_tokens", None)
        sent.pop("tokens", None)
        if timestamps is not None:
            timestamps["sent"] = monotonic()
        writer.write(json.dumps(sent).encode() + b"\n")
        await writer.drain()
        reply = json.loads(await reader.readline())
        if "prepare" in reply:
            try:
                payload, tokenizer = (prepared if prepared is not None else
                                      await asyncio.to_thread(encode_input, request, reply["prepare"]))
            except (ValueError, KeyError, OSError, struct.error) as error:
                return {"error": str(error)}
            writer.write(base64.b64encode(payload) + b"\n")
            if timestamps is not None:
                timestamps["input_sent"] = monotonic()
            await writer.drain()
            reply = json.loads(await reader.readline())
            if tokenizer and "result" in reply:
                result = reply["result"]
                result["text"] = tokenizer.decode(result["tokens"], skip_special_tokens=True)
        return reply
    finally:
        writer.close()


def hbm_rate(value):
    if value == "off":
        return 0
    try:
        return int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected off or bytes per thousand bus cycles") from error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", type=Path, default=Path("cnpu-serve.sock"))
    ops = parser.add_subparsers(dest="op", required=True)
    for name in ("pack", "start"):
        command = ops.add_parser(name)
        command.add_argument("--build", type=Path, required=True)
        command.add_argument("--data", type=Path, required=True)
    runtime = ops.add_parser("runtime")
    runtime.add_argument("--build", type=Path, required=True)
    runtime.add_argument("--target", type=Path, required=True)
    runtime.add_argument("--shape-policy", choices=("fixed", "adaptive"))
    build = ops.choices["pack"]
    ops.choices["start"].add_argument("--config", type=Path, default=Path(__file__).resolve().parents[2] / "configs/serve-mixed.json")
    build.add_argument("--target", type=Path, required=True)
    build.add_argument("--limits", type=Path)
    build.add_argument("--shape-policy", choices=("fixed", "adaptive"), default="fixed")
    build.add_argument("--models", type=Path, help=argparse.SUPPRESS)
    ops.choices["start"].add_argument("--checkpoint", type=Path,
                                      default=Path.home() / "proj/SimpleNNs/checkpoints/llama_3_2_1b")
    ops.choices["start"].add_argument("--device", default="/dev/xdma0")
    ops.choices["start"].add_argument("--timeout", type=float, default=3600)
    ops.choices["start"].add_argument("--input-timeout", type=float, default=30)
    ops.choices["start"].add_argument("--user-gid", type=int)
    ops.add_parser("status").add_argument("--test", type=int)
    ops.add_parser("stop")
    ops.add_parser("cancel").add_argument("id", type=int)
    test = ops.add_parser("test")
    test.add_argument("--kind", choices=("vision", "hbm", "llama"), default="vision")
    test.add_argument("--case", help="HBM workload or exact vision scenario name (e.g. pair)")
    test.add_argument("--scenario", type=str)
    test.add_argument("--rates", nargs="+", type=hbm_rate)
    test.add_argument("--models", nargs="+", metavar="MODEL")
    test.add_argument("--samples", nargs="+", metavar="MODEL=ID")
    test.add_argument("--matrix", action="store_true")
    test.add_argument("--warmup", type=int)
    test.add_argument("--iterations", type=int)
    test.add_argument("--core-ratio", choices=RATIOS)
    test.add_argument("--core-masks", nargs=2, type=lambda value: int(value, 0))
    test.add_argument("--quota-kib", nargs=2, type=int)
    config = ops.add_parser("config").add_subparsers(dest="config_op", required=True)
    settings = config.add_parser("set")
    settings.add_argument("--policy", choices=POLICIES)
    settings.add_argument("--granularity", choices=GRANULARITIES)
    settings.add_argument("--vision-execution", choices=("serial", "dual"))
    settings.add_argument("--core-ratio", choices=RATIOS)
    settings.add_argument("--core-masks", nargs=2, type=lambda value: int(value, 0))
    settings.add_argument("--shared-split-kib", type=lambda value: value if value == "equal" else int(value))
    rebalance = config.add_parser("rebalance")
    rebalance.add_argument("--boundary", choices=("request", "subgraph"), default="subgraph")
    rebalance.add_argument("--core-ratio", choices=RATIOS)
    rebalance.add_argument("--core-masks", nargs=2, type=lambda value: int(value, 0))
    rebalance.add_argument("--shared-split-kib", type=lambda value: value if value == "equal" else int(value))
    chat = ops.add_parser("chat")
    chat.add_argument("text")
    chat.add_argument("--session", type=int, default=0)
    chat.add_argument("--max-tokens", type=int, default=4)
    ops.add_parser("reset").add_argument("session", type=int)
    for command in (test, settings):
        command.add_argument("--hbm-rate", type=hbm_rate)
        command.add_argument("--sram-profile")
    infer = ops.add_parser("infer")
    infer.add_argument("model", metavar="MODEL")
    infer.add_argument("sample", type=int)
    test.add_argument("--plan", type=Path)
    wait = ops.add_parser("wait")
    wait.add_argument("id", type=int)
    wait.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.op == "runtime":
        write_runtime(args.build / "online", Target.load(args.target), shape_policy=args.shape_policy)
    elif args.op == "pack":
        pack(args)
    elif args.op == "start":
        start(args)
    else:
        request = {k: v for k, v in vars(args).items() if k not in ("socket", "output", "plan")}
        if args.op == "test" and args.plan:
            plan = json.loads(args.plan.read_text())
            if not isinstance(plan, dict) or "op" in plan:
                parser.error("expected an experiment plan object")
            request.update(plan)
        if request["op"] == "config":
            request["op"] = request.pop("config_op")
        endpoint = args.socket if request["op"] in USER_OPS else admin_socket(args.socket)
        reply = asyncio.run(call(endpoint, request))
        if args.op == "wait" and args.output and "result" in reply:
            from .static_report import save_service_hbm, save_service_matrix

            args.output.mkdir(parents=True, exist_ok=True)
            (args.output / "report.json").write_text(json.dumps(reply, indent=2) + "\n")
            report, cases = reply["result"]
            if report["hbm"]["scope"] == "sum_of_scenarios":
                save_service_hbm(report, cases, args.output)
                if report["request"].get("matrix") and report["request"].get("case") is None:
                    save_service_matrix(cases, args.output)
        print(json.dumps(reply))
        return int(reply.get("error") is not None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
