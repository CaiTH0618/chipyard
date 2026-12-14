"""Host side of a single CFOS run with blocking byte streams."""

from contextlib import contextmanager
import os
import select
import sys
import time
from types import SimpleNamespace

from cfos import CONSOLE, LINE, QWORD, REJECTED

READ, WRITE = 2, 3
REQUEST = CONSOLE + LINE.size
RESPONSE = REQUEST + LINE.size


class Console:
    def __init__(self, session, cookie, run, command, timeout):
        self.session, self.cookie, self.run = session, cookie, run
        _, _, _, self.inbox, self.in_capacity, self.outbox, self.out_capacity, _ = command
        self.timeout = timeout
        self.ack = 0
        self.eof = False

    def request(self, timeout=None):
        deadline = time.monotonic() + (self.timeout if timeout is None else timeout)
        while True:
            header = self.session.ready()
            if (header.session, header.staging, header.submitted) != (self.cookie, self.run, self.run):
                raise RuntimeError("CFOS console run changed")
            self.session.check_faults(self.session.harts())
            if header.done == self.run:
                if header.outcome == REJECTED:
                    raise RuntimeError("CFOS rejected console run")
                return None
            seq, kind, size, *_ = LINE.unpack(self.session.read(REQUEST, LINE.size))
            if seq != self.ack:
                # Read the descriptor after observing publication of the sequence.
                seq, kind, size, *_ = LINE.unpack(self.session.read(REQUEST, LINE.size))
                capacity = {READ: self.in_capacity, WRITE: self.out_capacity}.get(kind, 0)
                if seq != self.ack + 1 or not 0 < size <= capacity:
                    raise RuntimeError("invalid console request")
                return kind, size
            if time.monotonic() >= deadline:
                raise TimeoutError(f"CFOS console run {self.run} is still pending")
            time.sleep(.002)

    def respond(self, size):
        self.session.write(RESPONSE + QWORD.size, QWORD.pack(size))
        self.session.marker(RESPONSE, self.ack + 1)
        self.ack += 1

    def send(self, data):
        if self.eof:
            raise ValueError("console input has reached EOF")
        if not data:
            return
        pending = memoryview(data)
        while pending:
            request = self.request()
            if request is None or request[0] != READ:
                raise RuntimeError("application did not request console input")
            count = min(len(pending), request[1])
            self.session.board.write(self.inbox, pending[:count])
            self.respond(count)
            pending = pending[count:]

    def receive(self, size):
        data = bytearray()
        while len(data) < size:
            request = self.request()
            if request is None or request[0] != WRITE:
                raise RuntimeError("application did not send the requested console output")
            count = min(size - len(data), request[1])
            data.extend(self.session.board.read(self.outbox, count))
            self.respond(count)
        return bytes(data)

    def deliver_eof(self):
        self.respond(0)
        self.eof = True

    def finish(self):
        while (request := self.request()) is not None:
            if request[0] == READ:
                self.deliver_eof()
            else:
                self.respond(request[1])
        return self.session.collect(self.run, None, self.timeout, expected=self.cookie)


@contextmanager
def open_console(session, stream, image, buffer_bytes, timeout):
    args = SimpleNamespace(harts=1, stack_bytes=16384, output_bytes=buffer_bytes,
                           mem_bw_bytes_per_kcycle=0)
    with session.board.lock():
        cookie, run, command = session.launch(stream, image, args, None, console=True)
        yield Console(session, cookie, run, command, timeout)


def run_terminal(session, stream, image, buffer_bytes, timeout):
    with open_console(session, stream, image, buffer_bytes, timeout) as console:
        while (request := console.request()) is not None:
            kind, count = request
            if kind == WRITE:
                sys.stdout.buffer.write(console.receive(count))
                sys.stdout.buffer.flush()
            elif console.eof:
                console.deliver_eof()
            else:
                try:
                    while not select.select([sys.stdin], [], [], .25)[0]:
                        if console.request(timeout=.25) != request:
                            raise RuntimeError("console changed while waiting for terminal input")
                    data = os.read(sys.stdin.fileno(), count)
                except KeyboardInterrupt:
                    data = b""
                if data:
                    console.send(data)
                else:
                    console.deliver_eof()
        return console.finish()
