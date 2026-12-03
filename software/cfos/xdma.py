"""Linux XDMA transport for the VCU128 board control and coherent memory port."""
import ctypes
import errno
import fcntl
import mmap
import os
import struct
from contextlib import ExitStack, contextmanager

from elf_load import CHUNK

BAR_ID = 0x534F4301
READY_BIT = 2
START_BIT = 1
WORD = struct.Struct("<I")

libc = ctypes.CDLL(None, use_errno=True)
for name in ("pread", "pwrite"):
    fn = getattr(libc, name)
    fn.argtypes = (ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int64)
    fn.restype = ctypes.c_ssize_t


def transfer(fd, addr, size, data=None):
    # XDMA incrementing mode requires matching host/card page offsets.
    offset = addr % mmap.PAGESIZE
    with mmap.mmap(-1, offset + size) as buf:
        anchor = ctypes.c_char.from_buffer(buf)
        pointer = ctypes.addressof(anchor) + offset
        del anchor
        op = libc.pread if data is None else libc.pwrite
        if data is not None:
            buf[offset:offset + size] = data
        while True:
            count = op(fd, pointer, size, addr)
            if count >= 0 or ctypes.get_errno() != errno.EINTR:
                break
        if count < 0:
            error = ctypes.get_errno()
            raise OSError(error, f"XDMA at {addr:#x}: {os.strerror(error)}")
        if count != size:
            raise OSError(f"short XDMA transfer at {addr:#x}: {count}/{size}")
        if data is None:
            return buf[offset:offset + size]


class XDMA:
    def __init__(self, stack: ExitStack, prefix, read_only=False):
        self.user = self.open(stack, prefix + "_user", os.O_RDONLY if read_only else os.O_RDWR)
        self.bar = stack.enter_context(mmap.mmap(
            self.user, 4096, flags=mmap.MAP_SHARED,
            prot=mmap.PROT_READ if read_only else mmap.PROT_READ | mmap.PROT_WRITE))
        self.c2h = self.open(stack, prefix + "_c2h_0", os.O_RDONLY)
        self.h2c = None if read_only else self.open(stack, prefix + "_h2c_0", os.O_WRONLY)
        if WORD.unpack_from(self.bar, 0)[0] != BAR_ID:
            raise RuntimeError("unexpected board controller ID on user BAR")

    @staticmethod
    def open(stack, path, mode):
        fd = os.open(path, mode | os.O_SYNC | os.O_CLOEXEC)
        stack.callback(os.close, fd)
        return fd

    @contextmanager
    def lock(self):
        try:
            fcntl.flock(self.user, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("another CFOS command holds the board lock") from exc
        try:
            yield
        finally:
            fcntl.flock(self.user, fcntl.LOCK_UN)

    def flags(self):
        return WORD.unpack_from(self.bar, 8)[0]

    def start(self):
        if self.flags() & 3 != READY_BIT:
            raise RuntimeError("board is unready or START has already been used")
        WORD.pack_into(self.bar, 0x0C, START_BIT)
        if not self.flags() & START_BIT:
            raise RuntimeError("board START was not accepted")

    def write(self, addr, data):
        view = memoryview(data)
        for offset in range(0, len(data), CHUNK):
            chunk = view[offset:offset + CHUNK]
            transfer(self.h2c, addr + offset, len(chunk), chunk)

    def read(self, addr, size):
        return b"".join(transfer(self.c2h, addr + offset, min(CHUNK, size - offset))
                        for offset in range(0, size, CHUNK))
