"""Compile full Llama windows that reference a single immutable model image."""

from dataclasses import replace
import hashlib
import mmap
from pathlib import Path
from tempfile import TemporaryDirectory

from .backend.kernels import rotary
from .backend.kernels.streamed_matmul import SHAPED_WEIGHT_PANEL
from .backend.target import align
from .bundle import file_digest
from .compile import compile_bundle
from .models import llama_3_2_1b as llama


class ResidentWindows:
    constant_capacity = 64 * 1024

    def __init__(self, source, target, limits, build, *, shape_policy="fixed"):
        self.contract = source, target, limits
        self.build = build
        self.shape_policy = shape_policy
        self.manifest = llama.read_manifest(source)
        self.stages = llama.lower(source, self.manifest, window=llama.Window(0, llama.TOKENS))
        self.prefill_stages = next(i + 1 for i, stage in enumerate(self.stages)
                                   if stage.name == llama.SEGMENT_CUTS[-1])
        self.offsets = {}
        self.windows = {}
        self.build.mkdir(parents=True, exist_ok=True)
        self.image = self.build / "resident_weights.bin"
        alignment = max(target.dma_beat, target.mxu_beats[1])
        with TemporaryDirectory(prefix=".resident-", dir=self.build) as staging:
            image = Path(staging) / self.image.name
            with image.open("wb") as stream:
                def store(data, *, packed=False):
                    key = hashlib.sha256(data).digest()
                    if key not in self.offsets:
                        offset = align(stream.tell(), alignment)
                        stream.write(bytes(offset - stream.tell()))
                        stream.write(data)
                        self.offsets[key] = offset
                    return self.offsets[key]

                for stage in self.stages:
                    if stage.kind == "linear":
                        stage.params[0].address(store, target.mxu_shape[1], shaped=target.shaped,
                                                blocked=target.shaped and stage.cols % SHAPED_WEIGHT_PANEL == 0)
                    elif stage.kind == "rms_norm":
                        gamma = stage.params[0]
                        store(gamma.ljust(align(len(gamma), target.dma_beat), b"\0"))
                self.bytes = align(stream.tell(), alignment)
                stream.write(bytes(self.bytes - stream.tell()))
            self.sha256 = file_digest(image)
            # Give the Interpreter a private constants area immediately after the weights.
            # The deployed Host only uploads the immutable prefix at session startup.
            with image.open("ab") as stream:
                stream.truncate(self.bytes + self.constant_capacity)
            image.replace(self.image)

    def lower(self, window, *, runtime_context=0):
        config = self.manifest["llama"]
        coefficients = None if runtime_context else rotary.tables(
            llama.HEAD_DIM, range(window.prefix, window.prefix + window.rows),
            config["rope_theta"], config["rope_scaling"])
        stages = self.stages if window.emit_logits else self.stages[:self.prefill_stages]
        for stage in stages:
            rows = window.rows if stage.rows == llama.TOKENS else stage.rows
            params = stage.params
            if stage.kind == "rotary_embedding":
                params = (coefficients,)
            elif stage.kind == "scaled_dot_product_attention":
                params = (window.prefix,)
            yield replace(stage, rows=rows, params=params)

    def compile(self, window, *, runtime_context=0):
        key = window, runtime_context
        if key not in self.windows:
            source, target, limits = self.contract
            tag = f"runtime_{runtime_context}" if runtime_context else f"kv_{window.prefix}"
            output = self.build / f"{tag}_{window.rows}_{int(window.emit_logits)}"
            bundle = compile_bundle("llama_3_2_1b", source, target, output, limits=limits,
                                    configurations={target.cores: (limits.shared_spm_pool_bytes,)},
                                    window=window, resident_weights=self, runtime_context=runtime_context,
                                    shape_policy=self.shape_policy)
            self.windows[key] = output, bundle
        return self.windows[key]

    def map_weights(self):
        with self.image.open("rb") as file:
            return mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_COPY)
