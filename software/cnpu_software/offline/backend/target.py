"""Software-visible geometry exported by the CNPU generator."""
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
                or type(record.get("contract_tag")) is not int
                or not 0 < record["contract_tag"] < 1 << 64):
            raise ValueError("incompatible CNPU target description; regenerate it with make target")
        target = cls(**{**record, "mxu_shape": tuple(record["mxu_shape"]),
                        "mxu_beats": tuple(record["mxu_beats"])})
        if target.contract_tag != target.fingerprint():
            raise ValueError("CNPU target description does not match its hardware fingerprint")
        if target.mxu_shape != (SHAPES[0] if target.shaped else (4, 8, 4)):
            raise ValueError("MXU shape does not match the CNPU program format")
        shared = (target.shared_spm_bytes, target.shared_spm_slices, target.shared_spm_stripe, target.shared_spm_beat)
        if (not 1 <= target.cores <= 512 or not 1 <= target.contexts <= 32
                or not 0 < target.spad_bytes <= 1 << 19 or target.hbm_bytes <= 0
                or min(target.dma_beat, target.vpu_read_beat, target.vpu_write_beat) <= 0
                or any(n <= 0 or n & (n - 1) for n in shared)
                or target.shared_spm_slices * target.shared_spm_stripe > target.shared_spm_bytes
                or target.shared_spm_stripe < target.shared_spm_beat
                or not 1 <= target.shared_spm_dmas <= 32767 or target.shared_spm_base < 0
                or target.shared_spm_base % target.shared_spm_bytes
                or not 0 < target.global_events <= 65536):
            raise ValueError("invalid CNPU resource geometry")
        return target

    def require_backend(self):
        """Check the physical target before applying software SRAM limits."""
        if self.mxu_beats != (32, 64, 16, 16):
            raise ValueError(f"unsupported MXU transfer widths: {self.mxu_beats}")
        if (self.dma_beat, self.vpu_read_beat, self.vpu_write_beat) != (32, 32, 32) or self.hbm_base % 32:
            raise ValueError("compiler requires 32-byte DMA and VPU transfers and aligned HBM")
        if self.vpu_regs < 2 or self.vpu_reg_bytes < 32:
            raise ValueError("compiler requires at least two VPU registers of at least 32 bytes")
        if self.shared_spm_beat != 32:
            raise ValueError(f"compiler requires 32-byte SharedSPM beats, got {self.shared_spm_beat}")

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
