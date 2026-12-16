"""Reference for the Rocket-compatible in-place patch ABI."""
from dataclasses import dataclass
import struct

from .program import EVENT, INPUT, KV_APPEND, OUTPUT, ROPE, SHARED_BUS, SHARED_LOCAL, WEIGHTS, WORK
LIFETIMES = ((WEIGHTS, WORK), (INPUT, OUTPUT, KV_APPEND, ROPE), (SHARED_BUS, SHARED_LOCAL, EVENT))
LIFETIME_INDEX = dict(zip(("static", "request", "dynamic"), LIFETIMES, strict=True))
RELOCATION = struct.Struct("<IHHQ")
FIELDS = [struct.Struct(fmt) for fmt in ("<Q", "<Q", "<Q", "<Q", "<Q", "<I", "<H", "<Q", "<Q")]


def write_relocations(stream, relocations):
    """Write contiguous slices per lifecycle and symbol, indexed by the image."""
    groups = []
    buckets = {}
    for offset, symbol, addend in relocations:
        if not 0 <= symbol < len(FIELDS):
            raise ValueError("unsupported relocation symbol")
        buckets.setdefault(symbol, []).append((offset, addend))
    for lifetime, kinds in LIFETIME_INDEX.items():
        for kind in kinds:
            records = buckets.get(kind)
            if records:
                groups.append({"lifetime": lifetime, "kind": kind, "offset": stream.tell(), "count": len(records)})
                for offset, addend in records:
                    stream.write(RELOCATION.pack(offset, kind, 0, addend))
    return groups


class ImageBinder:
    def __init__(self, image, table, groups):
        self.image = image
        self.previous = {}
        self.groups = {}
        self.hbm_sites = {}
        self.local_sites = set()
        self.event_sites = set()
        sites = []
        for group in groups:
            kind, offset, count = group["kind"], group["offset"], group["count"]
            end = offset + count * RELOCATION.size
            lifetime = group["lifetime"]
            if (kind not in LIFETIME_INDEX.get(lifetime, ())
                    or kind in self.groups or count <= 0 or offset < 0 or offset % RELOCATION.size
                    or end > len(table)):
                raise ValueError("invalid relocation group")
            field = FIELDS[kind]
            records = []
            for site, symbol, reserved, addend in RELOCATION.iter_unpack(memoryview(table)[offset:end]):
                if (kind != symbol or reserved or site + field.size > len(image)
                        or (kind != EVENT and site % field.size)):
                    raise ValueError("invalid relocation record")
                records.append((site, addend))
                sites.append((site, site + field.size))
                if kind == SHARED_LOCAL:
                    self.local_sites.add(site)
                elif kind == EVENT:
                    self.event_sites.add(site)
                else:
                    self.hbm_sites[site] = kind
            self.groups[kind] = records, max(addend for _, addend in records)
        sites.sort()
        if any(left[1] > right[0] for left, right in zip(sites, sites[1:])):
            raise ValueError("overlapping relocation sites")

    def bind_lease(self, target, lease, event_base, event_count):
        values = lease.values(target, event_base, event_count)
        events = self.groups.get(EVENT)
        if events is not None and events[1] >= event_count:
            raise ValueError("image event outside its allocation")
        return self.bind(values)

    def bind(self, values):
        """Patch changed symbol slices; recompute from immutable record addends."""
        changes = []
        for kind, value in values.items():
            group = self.groups.get(kind)
            if group is None:
                continue
            if self.previous.get(kind) == value:
                continue
            records, max_addend = group
            field = FIELDS[kind]
            limit = 1 << (8 * field.size)
            if value < 0 or value + max_addend >= limit:
                raise ValueError("relocation value overflows its field")
            changes.append((kind, records, value, field))
        for kind, records, value, field in changes:
            for site, addend in records:
                field.pack_into(self.image, site, value + addend)
            self.previous[kind] = value
        return sum(len(records) for _, records, _, _ in changes)


def physical_cores(mask, limit):
    if not 0 < mask < 1 << limit:
        raise ValueError("invalid physical core mask")
    return [core for core in range(limit) if mask & (1 << core)]


@dataclass(frozen=True)
class Lease:
    base: int
    size: int

    def values(self, target, event_base, event_count):
        origin = target.shared_spm_base
        window_end = origin + target.shared_spm_bytes
        if (self.size <= 0 or self.base < origin or self.base + self.size > window_end
                or self.base % target.shared_spm_beat or self.size % target.shared_spm_beat):
            raise ValueError("invalid SharedSPM lease or alignment")
        if not 0 <= event_base <= event_base + event_count <= target.global_events:
            raise ValueError("event allocation outside target")
        return {SHARED_BUS: self.base, SHARED_LOCAL: self.base - origin, EVENT: event_base}
