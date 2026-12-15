from pathlib import Path
import os
import subprocess
from tempfile import TemporaryDirectory
import unittest


class MemBWTest(unittest.TestCase):
    def test_limit_readback_and_snapshot(self):
        software = Path(__file__).resolve().parents[1]
        rocket = software / "online/rocket"
        fdt = software.parents[1] / "toolchains/riscv-tools/riscv-isa-sim/fdt"
        with TemporaryDirectory() as temp:
            work = Path(temp)
            (work / "test_membw_mmio.h").write_text("""
uint32_t read_reg(struct membw device, unsigned offset);
void write_reg(struct membw device, unsigned offset, uint32_t value);
""")
            (work / "main.c").write_text("""
#include <assert.h>
#include "membw.h"

static uint32_t regs[14], ignore_rate;
uint32_t read_reg(struct membw device, unsigned offset)
{
    assert(device.base);
    return regs[offset / 4];
}
void write_reg(struct membw device, unsigned offset, uint32_t value)
{
    assert(device.base);
    if (offset == 8 && !ignore_rate)
        regs[2] = value;
    if (offset == 12)
        regs[2] = 0;
}
int main(void)
{
    struct membw device = {.base = 4096, .max = 64000};
    assert(membw_set(device, 2560));
    assert(!membw_set(device, 64001) && membw_rate(device) == 2560);
    assert(membw_set(device, 0));
    ignore_rate = 1;
    assert(!membw_set(device, 2560) && membw_rate(device) == 0);
    ignore_rate = 0;
    assert(membw_set(device, 2560));
    regs[4] = 123;
    regs[5] = 1;
    regs[12] = 7;
    struct membw_stats result = membw_finish(device);
    assert(result.cycles == (UINT64_C(1) << 32) + 123);
    assert(result.write_limited_cycles == 7 && membw_rate(device) == 0);
    assert(membw_set(device, 2560) && membw_rate(device) == 2560);
}
""")
            subprocess.run([os.environ.get("CC", "cc"), "-std=c11", "-Wall", "-Wextra", "-Werror",
                            "-DCNPU_TEST_MEMBW", "-ffunction-sections", "-Wl,--gc-sections",
                            f"-I{rocket}", f"-I{work}", f"-I{fdt}", str(rocket / "membw.c"),
                            str(work / "main.c"), "-o", str(work / "test")], check=True)
            subprocess.run([str(work / "test")], check=True)
