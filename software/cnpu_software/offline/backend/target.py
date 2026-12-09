"""Geometry exported by the Quad Scala configuration."""
from dataclasses import dataclass
import json


def align(size, alignment):
    return (size + alignment - 1) // alignment * alignment


@dataclass(frozen=True)
class Target:
    config: str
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

    @classmethod
    def from_record(cls, record):
        target = cls(**{**record, "mxu_shape": tuple(record["mxu_shape"]),
                        "mxu_beats": tuple(record["mxu_beats"])})
        if (target.config != "VCU128QuadCNPUSharedSPMConfig" or target.cores != 4
                or target.mxu_shape != (4, 8, 4) or target.dma_beat != 32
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

    @classmethod
    def load(cls, path):
        record = json.loads(path.read_text())
        if "shared_spm_base" not in record:
            raise ValueError("refresh the Quad target description with make target")
        return cls.from_record(record)
