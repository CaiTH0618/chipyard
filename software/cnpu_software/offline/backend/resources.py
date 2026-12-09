"""Software SRAM budgets, separate from the physical target description."""
from dataclasses import asdict, dataclass, replace
from decimal import Decimal, InvalidOperation
import hashlib
import json

KIB = 1024
MIB = KIB * KIB


def mib_bytes(value):
    try:
        size = Decimal(str(value)) * MIB
        if not size.is_finite() or size < 0 or size != size.to_integral_value():
            raise ValueError
        return int(size)
    except (InvalidOperation, ValueError) as error:
        raise ValueError(f"invalid MiB capacity: {value}") from error


@dataclass(frozen=True)
class Limits:
    private_spad_bytes_per_core: int = 128 * KIB
    shared_spm_pool_bytes: int = MIB
    shared_spm_lease_sizes_bytes: tuple = tuple(i * 256 * KIB for i in range(5))

    @classmethod
    def from_record(cls, record):
        return cls(**{**record, "shared_spm_lease_sizes_bytes": tuple(record["shared_spm_lease_sizes_bytes"])})

    @classmethod
    def load(cls, path=None):
        return cls.from_record(json.loads(path.read_text())) if path is not None else cls()

    @classmethod
    def from_bundle(cls, bundle):
        if "resources" in bundle:
            limits = cls.from_record(bundle["resources"])
            if bundle.get("resources_sha256") != limits.digest():
                raise ValueError("bundle SRAM profile checksum mismatch")
            return limits
        if bundle.get("format_version") == 5:
            raise ValueError("model bundle is missing its SRAM profile")
        target = bundle["target"]
        return cls(target["spad_bytes"], target["shared_spm_bytes"],
                   tuple(range(0, target["shared_spm_bytes"] + 1, MIB)))

    def record(self):
        return asdict(self)

    def digest(self):
        return hashlib.sha256(json.dumps(self.record(), sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    def effective_target(self, physical):
        private, pool, sizes = (self.private_spad_bytes_per_core, self.shared_spm_pool_bytes,
                                self.shared_spm_lease_sizes_bytes)
        alignment = max(*physical.mxu_beats, physical.dma_beat,
                        physical.vpu_read_beat, physical.vpu_write_beat)
        if type(private) is not int or not 0 < private <= physical.spad_bytes or private % alignment:
            raise ValueError("private Scratchpad software limit exceeds hardware or is misaligned")
        beat = physical.shared_spm_beat
        if type(pool) is not int or not 0 <= pool <= physical.shared_spm_bytes or pool % beat:
            raise ValueError("SharedSPM software pool exceeds hardware or is misaligned")
        if (not sizes or sizes[0] != 0 or any(type(n) is not int or not 0 <= n <= pool or n % beat for n in sizes)
                or tuple(sorted(set(sizes))) != sizes):
            raise ValueError("SharedSPM lease sizes must be sorted, aligned, unique, and within the software pool")
        return replace(physical, spad_bytes=private, shared_spm_bytes=pool)
