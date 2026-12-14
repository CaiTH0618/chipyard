"""Exercise reusable full-model windows through the CNPU interpreter."""

from contextlib import contextmanager
import hashlib
from time import monotonic

import numpy as np

from .backend.binder import Lease
from .llama_sequence import evaluate
from .models import llama_3_2_1b as llama


class InterpretedSession:
    def __init__(self, windows, weights):
        source, physical, limits = windows.contract
        embedding = windows.manifest["input_preprocessing"]["embedding_weight"]
        self.embedding = np.memmap(source / embedding["file"], "<f2", "r", shape=tuple(embedding["shape"]))
        if hashlib.sha256(self.embedding).hexdigest() != embedding["sha256"]:
            raise ValueError("embedding checksum mismatch")
        self.windows = windows
        self.weights = weights
        self.target = limits.effective_target(physical)
        self.lease = Lease(self.target.shared_spm_base, limits.shared_spm_pool_bytes)
        self.work = bytearray()
        self.committed = 0
        self.logits = None
        self.stats = None

    @classmethod
    @contextmanager
    def open(cls, windows):
        with windows.map_weights() as weights:
            yield cls(windows, weights)

    def reset(self):
        self.committed = 0
        self.logits = None
        self.stats = None

    def append(self, tokens, *, emit_logits):
        window = llama.Window(self.committed, len(tokens), emit_logits=emit_logits)
        if any(type(token) is not int or not 0 <= token < llama.VOCAB for token in tokens):
            raise ValueError("invalid token in window")
        cached = window in self.windows.windows
        start = monotonic()
        path, bundle = self.windows.compile(window)
        prepare_seconds = monotonic() - start
        payloads = {name: (path / name).read_bytes() for name in ("programs.bin", "relocations.bin")}
        constants = (path / "constants.bin").read_bytes()
        size = self.windows.bytes + len(constants)
        self.weights[self.windows.bytes:size] = constants
        with memoryview(self.weights)[:size] as weights:
            payloads["weights.bin"] = weights
            if bundle["work_bytes"] > len(self.work):
                self.work.extend(bytes(bundle["work_bytes"] - len(self.work)))
            self.logits = evaluate(bundle, payloads, self.target, self.lease, self.work, self.embedding[tokens])
        self.committed += len(tokens)
        self.stats = {"prefix": window.prefix, "append": window.rows, "cached": cached,
                      "prepare_seconds": prepare_seconds, "constant_bytes": len(constants),
                      "image_bytes": len(payloads["programs.bin"]),
                      "relocation_bytes": len(payloads["relocations.bin"])}
        return int(self.logits.argmax()) if emit_logits else None
