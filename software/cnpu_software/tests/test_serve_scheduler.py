from pathlib import Path
import os
import subprocess
from tempfile import TemporaryDirectory
import unittest

from online.host.wire import write_serve_header


class RocketScheduler(unittest.TestCase):
    def test_policy_and_request_fences(self):
        rocket = Path(__file__).resolve().parents[1] / "online" / "rocket"
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_serve_header(root / "serve_wire.h", (64, 64))
            source = root / "test.c"
            source.write_text("""
#include <assert.h>
#include <stdint.h>
#include "serve_wire.h"
#include "serve_scheduler.h"
int main(void)
{
    struct serve_candidate r[] = {
        {4, SERVE_INFER, 0, 1, 1},
        {1, SERVE_CHAT, 0, 300, 1},
        {3, SERVE_TEST, 0, 0, 1},
        {2, SERVE_CHAT, 0, 100, 1}
    };
    assert(serve_choose(r, 4, 0, 1) == 1);
    assert(serve_choose(r, 4, 1, 1) == 1);
    r[3].session = 1;
    assert(serve_choose(r, 4, 1, 1) == 3);
    r[1].ready = r[3].ready = 0;
    assert(serve_choose(r, 4, 1, 0) == -1);
    r[1].id = r[3].id = 0;
    assert(serve_choose(r, 4, 1, 1) == -1);
    assert(serve_choose(r, 4, 1, 0) == 2);
    assert(serve_should_yield(2, 0, 1, 0, 0, 12, 150));
    assert(!serve_should_yield(1, 0, 1, 0, 0, 12, 150));
    assert(!serve_should_yield(2, 0, 1, 1, 0, 12, 150));
    assert(!serve_should_yield(2, 0, 1, 0, 2, 12, 150));
    assert(!serve_should_yield(2, 0, 0, 0, 0, 12, 150));
    assert(serve_should_yield(2, 1, 0, 0, 2, 0, 150));
}
""")
            binary = root / "test"
            subprocess.run([os.environ.get("HOST_CC", "cc"), "-std=c11", "-I", str(root),
                            "-I", str(rocket), str(source), str(rocket / "serve_scheduler.c"),
                            "-o", str(binary)], check=True)
            subprocess.run([str(binary)], check=True)
