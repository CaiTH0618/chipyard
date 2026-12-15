"""Local CLI and single-owner CFOS console service for the Quad CNPU."""
import argparse
import asyncio
from collections import deque
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
import mmap
import struct
from time import monotonic

from offline.backend.target import Target
from offline.models import MODELS, export
from .runner import CFOS, DEFAULT_PAIR, app_marker, read_report
from .serve_profiles import pack_profiles
from .wire import (SERVE_BW_REPORT, SERVE_BW_STATE, SERVE_CAPS, SERVE_INFER, SERVE_INHERIT,
                   SERVE_LLAMA, SERVE_MAGIC, SERVE_MESSAGE, SERVE_PAIR, SERVE_PAIR_STATS, SERVE_PROFILE, SERVE_READY, SERVE_REWIND, SERVE_SET_BW, SERVE_STOP, SERVE_TEST)

BUFFER_BYTES = 1 << 20


class Board:
    def __init__(self, channel, data, plan, text=None):
        self.channel, self.data = channel, data
        self.text, self.llama = text, plan.get("llama")
        self.prefix = [0] * (self.llama["sessions"] if self.llama else 0)
        self.wire_seq = 0
        self.profiles = plan["profiles"]
        self.names = list(self.profiles)
        self.profile = self.names[0]
        self.models = {row["name"]: row for row in self.profiles[self.profile]["models"]}
        supported, maximum, rate, count = SERVE_CAPS.unpack(self.receive(SERVE_READY, 0, SERVE_CAPS.size))
        if count != len(self.names):
            raise RuntimeError("SRAM profile table does not match Rocket")
        self.max_rate = maximum if supported else None
        self.rate = rate
        self.version = 0

    def receive(self, op, seq, size=0):
        magic, operation, identifier, error, count = SERVE_MESSAGE.unpack(
            self.channel.receive(SERVE_MESSAGE.size))
        if (magic, operation, identifier) != (SERVE_MAGIC, op, seq):
            raise RuntimeError("invalid service reply")
        if count != (0 if error else size):
            raise RuntimeError("invalid service result size")
        if error:
            raise ValueError(f"Rocket rejected request with status {error}")
        return self.channel.receive(count) if count else b""

    def exchange(self, op, seq, value=0, data=b"", size=0):
        self.wire_seq += 1
        seq = self.wire_seq
        self.channel.send(SERVE_MESSAGE.pack(SERVE_MAGIC, op, seq, value, len(data)))
        if data:
            self.channel.send(data)
        return self.receive(op, seq, size)

    def chat(self, seq, request):
        session = request["session"]
        tokens = request["tokens"]
        before = self.prefix[session]
        if not before:
            tokens = [self.text.tokenizer.bos_token_id, *tokens]
        if not tokens or before + len(tokens) + request["max_tokens"] > self.llama["context"]:
            raise ValueError("dialogue exceeds the preloaded context")
        prefix = before
        started = monotonic()

        def window(ids, score):
            nonlocal prefix
            data = struct.pack("<3I", prefix, len(ids), score) + self.text.embedding[ids].tobytes()
            count, token = struct.unpack("<2I", self.exchange(SERVE_LLAMA, seq, session, data, size=8))
            if count != prefix + len(ids) or (score and token >= 128256):
                raise RuntimeError("invalid Llama window result")
            prefix = count
            return token

        try:
            candidate = None
            if not prefix and len(tokens) >= 32:
                candidate = window(tokens[:32], len(tokens) == 32)
                tokens = tokens[32:]
            for i, token in enumerate(tokens):
                candidate = window([token], i == len(tokens) - 1)
            first_token_seconds = monotonic() - started
            emitted = []
            for _ in range(request["max_tokens"]):
                if candidate == self.text.eos:
                    break
                emitted.append(candidate)
                candidate = window([candidate], True)
        except ValueError:
            self.exchange(SERVE_REWIND, seq, session, struct.pack("<I", before))
            raise
        self.prefix[session] = prefix
        return {"session": session, "tokens": emitted, "text": self.text.tokenizer.decode(emitted,
                skip_special_tokens=True), "prefix_before": before, "prefix_after": prefix,
                "first_token_seconds": first_token_seconds}

    def execute(self, seq, request):
        if request["op"] == "chat":
            return self.chat(seq, request)
        if request["op"] == "reset":
            session = request["session"]
            self.exchange(SERVE_REWIND, seq, session, struct.pack("<I", 0))
            self.prefix[session] = 0
            return {"session": session, "prefix_after": 0}
        if request["op"] in ("set", "test"):
            name = request.get("sram_profile")
            slot = SERVE_INHERIT if name is None else self.names.index(name)
            body = SERVE_PROFILE.pack(slot)
            name = self.profile if name is None else name
            plan = self.profiles[name]
            requested = request.get("hbm_rate")
            rate = SERVE_INHERIT if requested is None else requested
            expected = self.rate if requested is None else requested
        if request["op"] == "set":
            payload = self.exchange(SERVE_SET_BW, seq, rate, body, size=SERVE_BW_STATE.size)
            actual, version, profile = SERVE_BW_STATE.unpack(payload)
            if (actual, version, profile) != (expected, self.version + 1, self.names.index(name)):
                raise RuntimeError("unexpected configuration confirmed by Rocket")
            self.rate, self.version, self.profile = actual, version, name
            return {"hbm_rate": actual, "config_version": version, "sram_profile": name}
        if request["op"] == "test":
            payload = self.exchange(SERVE_TEST, seq, rate, body,
                                    size=SERVE_BW_REPORT.size + plan["output_bytes"])
            rate, restored, actual_profile, restored_profile, cycles, read, write, read_limited, write_limited = (
                SERVE_BW_REPORT.unpack_from(payload))
            if (rate, restored, actual_profile, restored_profile) != (
                    expected, self.rate, self.names.index(name), self.names.index(self.profile)):
                raise RuntimeError("unexpected test or restored configuration")
            report, cases = read_report(plan, payload[SERVE_BW_REPORT.size:])
            report["sram"] = {"profile": name, "restored_profile": self.profile, **plan["resources"]}
            report["hbm"] = {"supported": self.max_rate is not None, "rate": rate, "restored_rate": restored,
                             "online_config_version": self.version, "scope": "full_experiment_plan",
                             "bus_cycles": cycles, "read_bytes": read, "write_bytes": write,
                             "read_limited_cycles": read_limited, "write_limited_cycles": write_limited,
                             "observed_bytes_per_kcycle": (read + write) * 1000 / cycles if cycles else None}
            return report, cases
        if request["op"] == "stop":
            self.exchange(SERVE_STOP, seq)
            code = self.channel.finish()
            if code:
                raise RuntimeError(f"CFOS service exited with status {code}")
            return {"stopped": True}
        return self.infer(seq, request, self.prepare_input(request))

    def prepare_input(self, request):
        model = request["model"]
        source = self.data / model
        adapter = MODELS[model]
        manifest = adapter.read_manifest(source)
        raw = export.read_sample(source, manifest, "inputs", request["sample"])
        return export.pack_input(adapter, raw, self.models[model]["serve_input"])

    def infer(self, seq, request, packed):
        model = request["model"]
        logits = self.exchange(SERVE_INFER, seq, list(self.models).index(model), packed,
                               self.models[model]["output_cols"] * 2)
        return {"model": model, "sample": request["sample"], "logits_fp16_hex": logits.hex()}

    def execute_pair(self, first, second):
        inputs, results = {}, {}
        requests = {request["model"]: (seq, request) for seq, request in (first, second)}
        for model, (seq, request) in requests.items():
            try:
                inputs[model] = self.prepare_input(request)
            except (ValueError, IndexError, KeyError) as error:
                results[seq] = {"error": str(error)}
        if len(inputs) == 2:
            names = list(self.models)
            sizes = [self.models[name]["output_cols"] * 2 for name in names]
            payload = self.exchange(SERVE_PAIR, first[0], data=b"".join(inputs[name] for name in names),
                                    size=SERVE_PAIR_STATS.size + sum(sizes))
            elapsed, done0, done1, overlap = SERVE_PAIR_STATS.unpack_from(payload)
            if not 0 < min(done0, done1) <= max(done0, done1) <= elapsed or overlap not in (0, 1):
                raise RuntimeError("invalid online pair timing")
            batch = {"id": first[0], "cycles": elapsed, "overlap_observed": bool(overlap)}
            offset = SERVE_PAIR_STATS.size
            for name, size, done in zip(names, sizes, (done0, done1), strict=True):
                seq, request = requests[name]
                value = {"model": name, "sample": request["sample"], "pair": batch,
                         "device_done_cycles": done, "logits_fp16_hex": payload[offset:offset + size].hex()}
                results[seq] = {"result": value}
                offset += size
        elif inputs:
            model, packed = next(iter(inputs.items()))
            seq, request = requests[model]
            try:
                results[seq] = {"result": self.infer(seq, request, packed)}
            except ValueError as error:
                results[seq] = {"error": str(error)}
        return results


def pick_request(queue, policy):
    if policy != "sjf":
        return 0
    candidates = []
    sessions = set()
    for index, (_, request, _) in enumerate(queue):
        op = request["op"]
        if op not in ("infer", "chat"):
            break
        if op == "chat":
            session = request["session"]
            if session in sessions:
                continue
            sessions.add(session)
            cost = 250 * (len(request["tokens"]) + request["max_tokens"])
        else:
            cost = {"pointnet": 12, "mobilenet_v2": 28}.get(request["model"], 30)
        candidates.append((cost, index))
    return min(candidates)[1] if candidates else 0


class Service:
    def __init__(self, board):
        self.board = board
        self.queue = deque()
        self.ready = asyncio.Event()
        self.policy = "fifo"
        self.vision_execution = "serial"
        self.dispatched = 0
        self.results = {}
        self.pending_config = {}
        self.next_id = 0
        self.active = None
        self.closing = False
        self.stop_replied = asyncio.Event()
        self.error = None

    async def run(self):
        while not self.error:
            while not self.queue:
                self.ready.clear()
                await self.ready.wait()
            index = pick_request(self.queue, self.policy)
            seq, request, future = self.queue[index]
            del self.queue[index]
            work = [(seq, request, future)]
            if self.vision_execution == "dual" and request["op"] == "infer" and self.queue:
                index = pick_request(self.queue, self.policy)
                _, candidate, _ = self.queue[index]
                if candidate["op"] == "infer" and candidate["model"] != request["model"]:
                    work.append(self.queue[index])
                    del self.queue[index]
            self.active = {"id": seq, "op": request["op"]}
            if len(work) == 2:
                self.active = {"id": seq, "op": "infer_pair",
                               "requests": [{"id": key, "model": item["model"]} for key, item, _ in work]}
            if request["op"] in ("set", "test"):
                rate = request.get("hbm_rate")
                self.active["hbm_rate"] = self.board.rate if rate is None else rate
                self.active["sram_profile"] = request.get("sram_profile") or self.board.profile
            started = monotonic()
            try:
                if len(work) == 2:
                    replies = await asyncio.to_thread(self.board.execute_pair, *[item[:2] for item in work])
                else:
                    value = await asyncio.to_thread(self.board.execute, seq, request)
                    for option in ("policy", "vision_execution"):
                        if request.get(option) is not None:
                            setattr(self, option, request[option])
                            value[option] = request[option]
                    replies = {seq: {"result": value}}
            except (ValueError, IndexError, KeyError) as error:
                replies = {key: {"error": str(error)} for key, _, _ in work}
            except (RuntimeError, TimeoutError, OSError) as error:
                self.error = str(error)
                replies = {key: {"error": self.error} for key, _, _ in work}
            ended = monotonic()
            for key, item, future in work:
                self.dispatched += 1
                future.set_result({"id": key, **replies[key], "dispatch_order": self.dispatched,
                                   "queue_seconds": started - item["received"], "service_seconds": ended - started})
            self.active = None
            self.pending_config.pop(seq, None)
            if request["op"] == "stop" or self.error:
                break
        while self.queue:
            seq, _, result = self.queue.popleft()
            result.set_result({"id": seq, "error": self.error or "service stopped"})

    async def dispatch(self, request):
        op = request["op"]
        if op == "status":
            return {"active": self.active, "queued": len(self.queue), "policy": self.policy, "error": self.error,
                    "run_id": self.board.channel.run, "hbm_rate": self.board.rate,
                    "max_hbm_rate": self.board.max_rate, "config_version": self.board.version,
                    "sram_profile": self.board.profile, "vision_execution": self.vision_execution,
                    "sram_profiles": {name: plan["resources"] for name, plan in self.board.profiles.items()},
                    "pending_config": list(self.pending_config.values())}
        if op == "wait":
            key = request["id"]
            future = self.results[key]
            result = await asyncio.shield(future)
            self.results.pop(key, None)
            return result
        if op not in ("infer", "chat", "reset", "test", "stop", "set"):
            raise ValueError("unknown operation")
        if self.closing or self.error or len(self.queue) >= 32:
            raise ValueError(self.error or "service is busy or stopping")
        if op == "infer" and (request["model"] not in self.board.models
                              or type(request["sample"]) is not int or request["sample"] < 0):
            raise ValueError("invalid model or sample")
        if op == "test" and len(self.results) >= 32:
            raise ValueError("collect finished tests before submitting more")
        rate = request.get("hbm_rate")
        profile = request.get("sram_profile")
        policy = request.get("policy")
        if policy is not None and (op != "set" or policy not in ("fifo", "sjf")):
            raise ValueError("unknown scheduling policy")
        execution = request.get("vision_execution")
        if execution is not None and (op != "set" or execution not in ("serial", "dual")):
            raise ValueError("unknown vision execution mode")
        if op in ("chat", "reset"):
            session = request["session"]
            if not self.board.llama or type(session) is not int or not 0 <= session < len(self.board.prefix):
                raise ValueError("invalid Llama session")
        if op == "chat":
            text, count = request["text"], request["max_tokens"]
            if not isinstance(text, str) or not text or type(count) is not int or not 0 < count <= self.board.llama["context"]:
                raise ValueError("chat requires text and a valid token budget")
            request["tokens"] = self.board.text.tokenizer.encode(text, add_special_tokens=False)
        if op == "set" and profile is None and rate is None and policy is None and execution is None:
            raise ValueError("specify a policy, vision execution mode, SRAM profile, or HBM rate")
        if op == "set" and profile not in (None, "default") and getattr(self.board, "llama", None):
            raise ValueError("Llama online service requires the default SRAM profile")
        if op in ("set", "test") and profile is not None and profile not in self.board.profiles:
            raise ValueError("unknown SRAM profile")
        if op in ("set", "test") and rate is not None:
            if self.board.max_rate is None or type(rate) is not int or not 0 <= rate <= self.board.max_rate:
                raise ValueError("unsupported HBM bandwidth rate")
        self.next_id += 1
        seq = self.next_id
        future = asyncio.get_running_loop().create_future()
        request["received"] = monotonic()
        self.queue.append((seq, request, future))
        self.ready.set()
        if op == "set":
            pending = {"id": seq, "hbm_rate": rate, "sram_profile": profile}
            if policy is not None:
                pending["policy"] = policy
            if execution is not None:
                pending["vision_execution"] = execution
            self.pending_config[seq] = pending
        if op == "test":
            self.results[seq] = future
            return {"test_id": seq}
        if op == "stop":
            self.closing = True
        return await asyncio.shield(future)

    async def client(self, reader, writer):
        request = {}
        try:
            message = json.loads(await reader.readline())
            if not isinstance(message, dict):
                raise ValueError("expected a request object")
            request = message
            reply = await self.dispatch(request)
        except (ValueError, KeyError, TypeError) as error:
            reply = {"error": str(error)}
        try:
            writer.write(json.dumps(reply).encode() + b"\n")
            await writer.drain()
        except ConnectionError:
            pass
        finally:
            writer.close()
            if request.get("op") == "stop" and "result" in reply:
                self.stop_replied.set()


async def listen(service, path):
    mode = os.umask(0o177)
    try:
        server = await asyncio.start_unix_server(service.client, path)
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
    plan_bytes = (assets / "plan.json").read_bytes()
    elf = assets / "app.elf"
    with elf.open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as image:
        if image.find(app_marker(plan_bytes).encode()) < 0:
            raise ValueError("service ELF does not match its manifest")
    plan = json.loads(plan_bytes)
    text = None
    if "llama" in plan:
        from .serve_llama import TextInput
        text = TextInput(args.data / "llama_3_2_1b", args.checkpoint, plan["llama"])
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
            board = Board(channel, args.data, plan, text)
            asyncio.run(listen(Service(board), args.socket))


def pack(args):
    target = Target.load(args.target)
    pack_profiles(args.build, args.models, args.data, target, args.limits, with_llama=not args.vision_only)


async def call(path, request):
    reader, writer = await asyncio.open_unix_connection(path)
    try:
        writer.write(json.dumps(request).encode() + b"\n")
        await writer.drain()
        return json.loads(await reader.read())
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
    build = ops.choices["pack"]
    build.add_argument("--vision-only", action="store_true")
    for name in ("target", "models", "limits"):
        build.add_argument("--" + name, type=Path, required=name != "limits")
    ops.choices["start"].add_argument("--checkpoint", type=Path,
                                      default=Path.home() / "proj/SimpleNNs/checkpoints/llama_3_2_1b")
    ops.choices["start"].add_argument("--device", default="/dev/xdma0")
    ops.choices["start"].add_argument("--timeout", type=float, default=3600)
    for name in ("status", "stop"):
        ops.add_parser(name)
    test = ops.add_parser("test")
    config = ops.add_parser("config").add_subparsers(dest="config_op", required=True)
    settings = config.add_parser("set")
    settings.add_argument("--policy", choices=("fifo", "sjf"))
    settings.add_argument("--vision-execution", choices=("serial", "dual"))
    chat = ops.add_parser("chat")
    chat.add_argument("text")
    chat.add_argument("--session", type=int, default=0)
    chat.add_argument("--max-tokens", type=int, default=4)
    ops.add_parser("reset").add_argument("session", type=int)
    for command in (test, settings):
        command.add_argument("--hbm-rate", type=hbm_rate)
        command.add_argument("--sram-profile")
    infer = ops.add_parser("infer")
    infer.add_argument("model", choices=DEFAULT_PAIR)
    infer.add_argument("sample", type=int)
    ops.add_parser("wait").add_argument("id", type=int)
    args = parser.parse_args()
    if args.op == "pack":
        pack(args)
    elif args.op == "start":
        start(args)
    else:
        request = {k: v for k, v in vars(args).items() if k != "socket"}
        if request["op"] == "config":
            request["op"] = request.pop("config_op")
        reply = asyncio.run(call(args.socket, request))
        print(json.dumps(reply))
        return int(reply.get("error") is not None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
