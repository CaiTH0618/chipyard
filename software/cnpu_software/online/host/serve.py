"""Local window proxy and client for the Rocket CNPU service."""
import argparse
import asyncio
import base64
from collections import deque
from contextlib import ExitStack
from dataclasses import dataclass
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
from .runner import CFOS, RATIOS, read_report
from .serve_assets import OFFER, prepare_registry
from .serve_profiles import pack_profiles, write_runtime
from .serve_tests import llama_results, prepare_llama, prepare_vision
from .wire import (ONLINE_COMMAND, ONLINE_RESULT, REQUEST_SLOTS, SERVE_BW_REPORT, SERVE_CHAT,
                   SERVE_INFER, SERVE_INHERIT, SERVE_MAGIC, SERVE_MAIL, SERVE_MESSAGE, SERVE_RESET,
                   SERVE_REBALANCE, SERVE_SET, SERVE_STATE, SERVE_STOP, SERVE_TEST)

BUFFER_BYTES = 1 << 20
LOCAL_LIMIT = 8 << 20
WORD = struct.Struct("<I")
POLICIES = ("fifo", "sjf", "preempt")
LLAMA_TIMING = struct.Struct("<4Q")
LLAMA_SUBGRAPH_TIMING = struct.Struct("<5Q")
VISION_TIMING = struct.Struct("<3Q")
OPS = {"infer": SERVE_INFER, "chat": SERVE_CHAT, "test": SERVE_TEST, "set": SERVE_SET,
       "reset": SERVE_RESET, "stop": SERVE_STOP, "rebalance": SERVE_REBALANCE}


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
        self.refresh()

    def refresh(self):
        raw = SERVE_STATE.unpack(self.dma.read(self.state_address, SERVE_STATE.size))
        pause, rate, profile, version, policy, dual, masks, split, a, b, queued, test = raw
        masks = [masks & 15, masks >> 4]
        self.snapshot = {
            "run_id": self.channel.run, "max_hbm_rate": self.max_rate, "hbm_rate": rate,
            "models": [*self.models, *(("llama_3_2_1b",) if self.plan.get("llama") else ())],
            "sram_profile": self.profiles[profile], "config_version": version,
            "model_profiles": {name: row["profiles"] for name, row in self.plan["registered"].items()},
            "policy": POLICIES[policy], "vision_execution": ("serial", "dual")[dual],
            "core_masks": masks, "core_ratio": ":".join(str(mask.bit_count()) for mask in masks),
            "shared_split_kib": "equal" if split == SERVE_INHERIT else split // 1024,
            "active": [{"id": key, "context": i} for i, key in enumerate((a, b)) if key],
            "queued": queued, "test_id": test or None,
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
        fields = ONLINE_COMMAND.pack(item.id, 0, OPS[op], model, 0,
                                     SERVE_INHERIT if profile is None else self.profiles.index(profile),
                                     SERVE_INHERIT if rate is None else rate,
                                     SERVE_INHERIT if policy is None else POLICIES.index(policy),
                                     SERVE_INHERIT if dual is None else ("serial", "dual").index(dual),
                                     packed_masks, split)
        self.dma.write(address + WORD.size, fields[WORD.size:])
        self.dma.write(address, fields[:WORD.size])

    def cycle(self, pending, slots):
        pause = self.refresh()
        if pause:
            self.dma.write(self.ack_address, WORD.pack(pause))
            # CFOS polls BRAM here. Rocket sends the notification after HBM measurement.
            if WORD.unpack(self.channel.receive(WORD.size))[0] != pause:
                raise RuntimeError("invalid test transport resume")
            self.refresh()
        completed = []
        for index, item in list(slots.items()):
            address = self.base + index * self.stride
            if WORD.unpack(self.dma.read(address + 64, WORD.size))[0] == item.id:
                raw = ONLINE_RESULT.unpack(self.dma.read(address + 64, ONLINE_RESULT.size))
                identifier, status, count, context, order, transitions, started, done = raw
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
                if transitions >> 16:
                    reply["core_masks_used"] = [mask for mask in range(1, 16) if transitions & (1 << (16 + mask))]
                completed.append((item, reply))
                del slots[index]
            elif monotonic() - item.published > self.channel.timeout:
                raise TimeoutError(f"Rocket request {item.id} did not complete")
        if any(item.request["op"] == "stop" for item, _ in completed):
            if self.channel.finish():
                raise RuntimeError("CFOS service exited with an error")
            return completed
        for index in range(REQUEST_SLOTS):
            if index not in slots and pending:
                item = pending.popleft()
                item.published = monotonic()
                slots[index] = item
                self.header(self.base + index * self.stride, item)
        for index, item in slots.items():
            if item.sent or item.payload is None:
                continue
            address = self.base + index * self.stride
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
            return reply | {"error": f"Rocket rejected request with status {status}"}
        request = item.request
        match request["op"]:
            case "infer":
                if self.plan.get("vision_timing"):
                    model = self.models[request["model"]]
                    logits_bytes = model["output_cols"] * 2
                    if len(payload) != logits_bytes + VISION_TIMING.size:
                        raise RuntimeError("invalid Rocket vision result")
                    bind, device, longest = VISION_TIMING.unpack_from(payload, logits_bytes)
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
                _, rate, profile, version, policy, dual, masks, split, *_ = SERVE_STATE.unpack(payload)
                value = {"hbm_rate": rate, "sram_profile": self.profiles[profile], "config_version": version,
                         "policy": POLICIES[policy], "vision_execution": ("serial", "dual")[dual],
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
                    report, cases = read_report(item.test_plan, data)
                report["sram"] = {"profile": name, "restored_profile": self.profiles[previous], **plan["resources"]}
                report["hbm"] = {"supported": self.max_rate is not None, "rate": rate, "restored_rate": restored,
                                 "scope": "full_experiment_plan", "bus_cycles": cycles, "read_bytes": read,
                                 "write_bytes": write, "read_limited_cycles": rlimited, "write_limited_cycles": wlimited,
                                 "observed_bytes_per_kcycle": (read + write) * 1000 / cycles if cycles else None}
                if request.get("kind") == "hbm":
                    report["hbm"] = {"scope": "per_case", "restored_rate": restored}
                report["request"] = {key: val for key, val in request.items() if key != "op" and val is not None}
                value = (report, cases)
        return reply | {"result": value, "elapsed_seconds": monotonic() - item.received}


class Service:
    def __init__(self, board):
        self.board = board
        self.pending = deque()
        self.slots = {}
        self.inflight = {}
        self.tests = {}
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
        if op == "test" and len(self.tests) >= 32:
            raise ValueError("collect finished tests before submitting more")
        if op == "infer" and request["model"] not in self.board.models:
            raise ValueError("unknown model")
        if op in ("chat", "reset") and (type(request["session"]) is not int or not 0 <= request["session"] < 2):
            raise ValueError("invalid session")
        if request.get("sram_profile") not in (None, *self.board.profiles):
            raise ValueError("unknown SRAM profile")
        for key, choices in (("policy", POLICIES), ("vision_execution", ("serial", "dual")),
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
            self.tests[item.id] = item.future
        self.closing = op == "stop"
        return item

    async def run(self):
        try:
            while True:
                # A single transport owner performs each board cycle.
                for item, reply in await asyncio.to_thread(self.board.cycle, self.pending, self.slots):
                    self.inflight.pop(item.id)
                    item.future.set_result(reply)
                    if item.request["op"] == "stop":
                        return
                await asyncio.sleep(.002)
        except (ValueError, RuntimeError, OSError, TimeoutError) as error:
            self.error = str(error)
            for item in self.inflight.values():
                if not item.future.done():
                    item.future.set_result({"id": item.id, "error": self.error})

    async def client(self, reader, writer):
        item = None
        try:
            request = json.loads(await reader.readline())
            if not isinstance(request, dict):
                raise ValueError("expected a request object")
            op = request["op"]
            if op == "status":
                active_test = self.board.snapshot.get("test_id")
                reply = self.board.snapshot | {"error": self.error, "tests": [
                    {"id": test_id, "state": ("failed" if future.result().get("error") else "completed")
                     if future.done() else ("running" if active_test == test_id else "queued")}
                    for test_id, future in self.tests.items()
                ], "pending_config": [
                    {"id": item.id, **{key: value for key, value in item.request.items() if key != "op"}}
                    for item in self.inflight.values() if item.request["op"] in ("set", "rebalance")
                ]}
            elif op == "wait":
                reply = await asyncio.shield(self.tests[request["id"]])
                self.tests.pop(request["id"], None)
            else:
                if op == "test":
                    request["sram_profile"] = request.get("sram_profile") or "default"
                item = self.register(request)
                if op == "test":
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
                    if len(payload) > self.board.output - 128 or plan["output_bytes"] + SERVE_BW_REPORT.size > self.board.max_output:
                        raise ValueError("test exceeds board transport capacity")
                    item.payload, item.test_plan = payload, plan
                if item.payload is None:
                    writer.write(json.dumps({"prepare": self.board.client_info}).encode() + b"\n")
                    await writer.drain()
                    packed = base64.b64decode((await reader.readline()).strip(), validate=True)
                    if len(packed) > self.board.output - 128:
                        raise ValueError("input exceeds transport capacity")
                    item.payload = packed
                reply = {"test_id": item.id} if op == "test" else await asyncio.shield(item.future)
        except (ValueError, KeyError, TypeError, OSError) as error:
            reply = {"error": str(error)}
        finally:
            if item and item.payload is None:
                if item.request["op"] == "test":
                    self.tests.pop(item.id, None)
                item.payload = b""
        try:
            writer.write(json.dumps(reply).encode() + b"\n")
            await writer.drain()
        except ConnectionError:
            pass
        finally:
            writer.close()
            if item and item.request["op"] == "stop":
                self.stop_replied.set()


async def listen(service, path):
    mode = os.umask(0o177)
    try:
        server = await asyncio.start_unix_server(service.client, path, limit=LOCAL_LIMIT)
    finally:
        os.umask(mode)
    try:
        async with server:
            await service.run()
            if service.closing and not service.error:
                await service.stop_replied.wait()
    finally:
        path.unlink(missing_ok=True)
    if service.error:
        raise RuntimeError(service.error)

def start(args):
    if args.socket.exists() or args.socket.is_symlink():
        raise ValueError(f"socket path already exists: {args.socket}")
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
            asyncio.run(listen(Service(board), args.socket))


def pack(args):
    target = Target.load(args.target)
    pack_profiles(args.build, args.data, target, args.limits)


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


async def call(path, request):
    reader, writer = await asyncio.open_unix_connection(path, limit=LOCAL_LIMIT)
    try:
        sent = dict(request)
        sent.pop("text", None)
        sent.pop("max_tokens", None)
        writer.write(json.dumps(sent).encode() + b"\n")
        await writer.drain()
        reply = json.loads(await reader.readline())
        if "prepare" in reply:
            try:
                payload, tokenizer = await asyncio.to_thread(encode_input, request, reply["prepare"])
            except (ValueError, KeyError, OSError, struct.error) as error:
                return {"error": str(error)}
            writer.write(base64.b64encode(payload) + b"\n")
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
    build = ops.choices["pack"]
    ops.choices["start"].add_argument("--config", type=Path, default=Path(__file__).resolve().parents[2] / "configs/serve-mixed.json")
    build.add_argument("--target", type=Path, required=True)
    build.add_argument("--limits", type=Path)
    build.add_argument("--models", type=Path, help=argparse.SUPPRESS)
    ops.choices["start"].add_argument("--checkpoint", type=Path,
                                      default=Path.home() / "proj/SimpleNNs/checkpoints/llama_3_2_1b")
    ops.choices["start"].add_argument("--device", default="/dev/xdma0")
    ops.choices["start"].add_argument("--timeout", type=float, default=3600)
    for name in ("status", "stop"):
        ops.add_parser(name)
    test = ops.add_parser("test")
    test.add_argument("--kind", choices=("vision", "hbm", "llama"), default="vision")
    test.add_argument("--case")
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
    settings.add_argument("--vision-execution", choices=("serial", "dual"))
    settings.add_argument("--core-ratio", choices=RATIOS)
    settings.add_argument("--core-masks", nargs=2, type=lambda value: int(value, 0))
    settings.add_argument("--shared-split-kib", type=lambda value: value if value == "equal" else int(value))
    rebalance = config.add_parser("rebalance")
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
        write_runtime(args.build / "online", Target.load(args.target))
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
        reply = asyncio.run(call(args.socket, request))
        if args.op == "wait" and args.output and "result" in reply:
            from .static_report import save_service_matrix

            args.output.mkdir(parents=True, exist_ok=True)
            (args.output / "report.json").write_text(json.dumps(reply, indent=2) + "\n")
            _, cases = reply["result"]
            if cases and all(case.get("name", "").startswith("repeat_") for case in cases):
                save_service_matrix(cases, args.output)
        print(json.dumps(reply))
        return int(reply.get("error") is not None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
