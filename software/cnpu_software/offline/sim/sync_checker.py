"""Event ordering and SharedSPM byte-range checks for the functional scheduler."""

SHARED_MEMBER = "shared"


class GroupSync:
    def __init__(self, flows, event_count, beat):
        self.flows = {flow: index for index, flow in enumerate(flows)}
        self.clocks = {flow: [0] * len(flows) for flow in flows}
        self.events = [[] for _ in range(event_count)]
        self.local = {}
        self.beat = beat
        self.writers = {}
        self.readers = {}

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
        if start % self.beat or stop % self.beat:
            raise ValueError(f"unaligned SharedSPM access at PC {pc:#x}")
        clock = self.clocks[flow]
        own = self.tick(flow)
        for block in range(start // self.beat, stop // self.beat):
            writer = self.writers.get(block)
            if writer is not None and clock[writer[0]] < writer[1]:
                raise ValueError(f"SharedSPM live-slot race at PC {pc:#x}: unordered write")
            if write:
                readers = self.readers.pop(block, None)
                if readers and any(clock[index] < step for index, step in readers.items()):
                    raise ValueError(f"SharedSPM live-slot overwrite at PC {pc:#x}: reader still owns bytes")
                self.writers[block] = own
            else:
                if writer is None:
                    raise ValueError(f"SharedSPM read of unpublished bytes at PC {pc:#x}")
                self.readers.setdefault(block, {})[own[0]] = own[1]
