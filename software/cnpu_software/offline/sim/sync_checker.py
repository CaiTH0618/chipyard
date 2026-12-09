"""Event ordering and SharedSPM byte-range checks for the functional scheduler."""

SHARED_MEMBER = "shared"


class GroupSync:
    def __init__(self, flows, event_count):
        self.flows = {flow: index for index, flow in enumerate(flows)}
        self.clocks = {flow: [0] * len(flows) for flow in flows}
        self.events = [[] for _ in range(event_count)]
        self.local = {}
        self.writers = []
        self.readers = []

    def tick(self, flow):
        index = self.flows[flow]
        clock = self.clocks[flow]
        clock[index] += 1
        return index, clock[index]

    def publish(self, flow, releases):
        self.tick(flow)
        releases.append(tuple(self.clocks[flow]))

    def wait(self, flow, release):
        clock = self.clocks[flow]
        for index, step in enumerate(release):
            clock[index] = max(clock[index], step)

    def access(self, flow, pc, write, start, stop):
        """Check actual overlap and ordering, including races hidden by traversal order."""
        clock = self.clocks[flow]
        own = self.tick(flow)
        covered = 0
        for lo, hi, (index, step) in self.writers:
            intersection = min(hi, stop) - max(lo, start)
            if intersection > 0:
                covered += intersection
                if clock[index] < step:
                    raise ValueError(f"SharedSPM live-slot race at PC {pc:#x}: unordered write")
        if not write:
            if covered != stop - start:
                raise ValueError(f"SharedSPM read of unpublished bytes at PC {pc:#x}")
            self.readers.append((start, stop, own))
            return

        for lo, hi, (index, step) in self.readers:
            if lo < stop and start < hi and clock[index] < step:
                raise ValueError(f"SharedSPM live-slot overwrite at PC {pc:#x}: reader still owns bytes")

        def subtract(ranges):
            result = []
            for lo, hi, owner in ranges:
                if hi <= start or lo >= stop:
                    result.append((lo, hi, owner))
                else:
                    if lo < start:
                        result.append((lo, start, owner))
                    if hi > stop:
                        result.append((stop, hi, owner))
            return result

        self.writers = subtract(self.writers)
        self.writers.append((start, stop, own))
        self.readers = subtract(self.readers)
