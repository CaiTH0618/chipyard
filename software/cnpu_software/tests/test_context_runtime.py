"""Run the real Rocket scenario loop against two independently ticking contexts."""
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

from offline.backend.contract import write_c_header
from online.host.wire import write_header


class ContextRuntime(unittest.TestCase):
    def test_donor_restarts_while_receiver_is_busy(self):
        sw = Path(__file__).resolve().parents[1]
        root = sw.parents[1]
        with TemporaryDirectory() as path:
            tmp = Path(path)
            write_c_header(tmp / "cnpu_contract.h")
            write_header(tmp / "cnpu_wire.h")
            (tmp / "assets.h").write_text("""
#define LOGITS_STRIDE 64
#define WORK_BYTES 64
#define BINDING_COUNT 2
#define CONFIG_COUNT 4
#define SEGMENT_COUNT 4
#define GLOBAL_EVENTS 32
#define SHARED_POOL_BYTES (3u << 20)
#define PRIVATE_SPM_BYTES (128u << 10)
#define SHARED_BASE 0x30000000u
#define TARGET_MMIO_BASE 0x10060000u
#define TARGET_CONTRACT_TAG UINT64_C(0x0123456789abcdef)
#define INPUT_BYTES 64
#define OUTPUT_BYTES 128
#define SCENARIO_COUNT 1
#define RELOCATION_BYTES 1
""")
            (tmp / "test_mmio.h").write_text("""
static uint64_t cycle(void);
static void fence(void) {}
static uint32_t read_reg(uintptr_t offset);
static void write_reg(uintptr_t offset, uint32_t value);
""")
            binary = tmp / "test"
            includes = [tmp, sw / "online/rocket", root / "software/cfos/include",
                        root / "generators/cnpu/software/include",
                        root / "toolchains/riscv-tools/riscv-isa-sim/fdt"]
            subprocess.run([os.environ.get("HOST_CC", "cc"), "-std=c11", "-O2", "-DCNPU_TEST_MMIO",
                            "-ffunction-sections", "-fdata-sections", "-fno-builtin",
                            *[f"-I{x}" for x in includes], str(sw / "tests/context_runtime.c"),
                            str(sw / "online/rocket/runtime.c"), "-Wl,--gc-sections", "-o", str(binary)],
                           check=True)
            subprocess.run([str(binary)], check=True, timeout=5)
