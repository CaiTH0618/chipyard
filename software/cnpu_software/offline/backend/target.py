"""Geometry exported by the Quad Scala configuration."""
from dataclasses import dataclass, field
import json

from .contract import PROGRAM_TAG, SHAPED_PROGRAM_TAG, SHAPES, fingerprint


def align(size, alignment):
    return (size + alignment - 1) // alignment * alignment


@dataclass(frozen=True)
class Target:
    config: str = field(compare=False)
    cores: int
    spad_bytes: int
    dma_beat: int
    mxu_shape: tuple
    mxu_beats: tuple
    vpu_read_beat: int
    vpu_write_beat: int
    vpu_regs: int
    vpu_reg_bytes: int
    hbm_base: int
    hbm_bytes: int
    shared_spm_base: int
    shared_spm_bytes: int
    shared_spm_beat: int
    shared_spm_stripe: int
    shared_spm_slices: int
    shared_spm_dmas: int
    global_events: int
    contract_tag: int
    program_tag: int
    mmio_base: int
    mmio_bytes: int
    contexts: int
    vpu_row_buffer_bytes: int

    @property
    def shaped(self):
        return self.program_tag == SHAPED_PROGRAM_TAG

    @classmethod
    def from_record(cls, record):
        program_tag = record.get("program_tag")
        if (program_tag not in (PROGRAM_TAG, SHAPED_PROGRAM_TAG)
                or (record.get("config") == "QuadShapedCNPUConfig" and program_tag != SHAPED_PROGRAM_TAG)
                or type(record.get("contract_tag")) is not int
                or not 0 < record["contract_tag"] < 1 << 64):
            raise ValueError("incompatible CNPU target description; regenerate it with make target")
        target = cls(**{**record, "mxu_shape": tuple(record["mxu_shape"]),
                        "mxu_beats": tuple(record["mxu_beats"])})
        if target.contract_tag != target.fingerprint():
            raise ValueError("CNPU target description does not match its hardware fingerprint")
        if (target.config not in ("VCU128QuadCNPUSharedSPMConfig", "QuadShapedCNPUConfig") or target.cores != 4 or target.contexts != 2
                or target.mxu_shape != (SHAPES[0] if target.shaped else (4, 8, 4)) or target.dma_beat != 32
                or target.vpu_read_beat != 32 or target.vpu_write_beat != 32
                or target.mxu_beats != (32, 64, 16, 16)
                or target.vpu_regs < 2 or target.vpu_reg_bytes < 32
                or target.spad_bytes <= 0 or target.hbm_base % 32
                or target.hbm_bytes <= 0 or target.shared_spm_base < 0
                or target.shared_spm_beat != 32 or target.shared_spm_stripe != 64
                or target.shared_spm_slices != 8 or target.shared_spm_bytes != 4 << 20
                or target.shared_spm_base % target.shared_spm_bytes or target.shared_spm_dmas != 2
                or not 0 < target.global_events <= 65536):
            raise ValueError("unsupported Quad compiler geometry")
        return target

    def fingerprint(self):
        return fingerprint((self.mmio_base, self.mmio_bytes, self.cores, self.contexts, self.spad_bytes, self.dma_beat,
                            *self.mxu_shape, *self.mxu_beats, self.vpu_read_beat, self.vpu_write_beat,
                            self.vpu_regs, self.vpu_reg_bytes, self.vpu_row_buffer_bytes, self.shared_spm_base,
                            self.shared_spm_bytes, self.shared_spm_beat, self.shared_spm_stripe,
                            self.shared_spm_slices, self.shared_spm_dmas, self.global_events,
                            self.hbm_base, self.hbm_bytes), size=8, shaped=self.shaped)

    @classmethod
    def load(cls, path):
        return cls.from_record(json.loads(path.read_text()))
