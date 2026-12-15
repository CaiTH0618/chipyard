#include "membw.h"

#include <libfdt.h>

enum { ID = 0, MAX = 4, RATE = 8, FINISH = 12, COUNTERS = 16 };

#ifndef CNPU_TEST_MEMBW
static uint32_t read_reg(struct membw device, unsigned offset)
{
    return *(volatile uint32_t *)(device.base + offset);
}

static void write_reg(struct membw device, unsigned offset, uint32_t value)
{
    *(volatile uint32_t *)(device.base + offset) = value;
    __asm__ volatile ("fence iorw, iorw" ::: "memory");
}
#else
#include "test_membw_mmio.h"
#endif

struct membw membw_discover(const void *dtb)
{
    if (!dtb || fdt_check_header(dtb))
        return (struct membw){0};
    int node = fdt_node_offset_by_compatible(dtb, -1, "chipyard,mem-bw-controller");
    if (node < 0)
        return (struct membw){0};
    int parent = fdt_parent_offset(dtb, node);
    int ac = fdt_address_cells(dtb, parent), sc = fdt_size_cells(dtb, parent), len;
    const fdt32_t *reg = fdt_getprop(dtb, node, "reg", &len);
    if (!reg || ac < 1 || ac > 2 || sc < 1 || sc > 2 || len < (ac + sc) * 4)
        return (struct membw){0};
    uint64_t base = 0, size = 0;
    for (int i = 0; i < ac; ++i)
        base = (base << 32) | fdt32_to_cpu(reg[i]);
    for (int i = 0; i < sc; ++i)
        size = (size << 32) | fdt32_to_cpu(reg[ac + i]);
    if (!base || base % 4096 || size != 4096 || base > UINTPTR_MAX - size)
        return (struct membw){0};
    struct membw device = {.base = base};
    if (read_reg(device, ID) != UINT32_C(0x4d425731))
        return (struct membw){0};
    device.max = read_reg(device, MAX);
    return device;
}

uint32_t membw_rate(struct membw device)
{
    return device.base ? read_reg(device, RATE) : 0;
}

int membw_set(struct membw device, uint32_t rate)
{
    if (!device.base)
        return rate == 0;
    if (rate > device.max)
        return 0;
    write_reg(device, RATE, rate);
    return membw_rate(device) == rate;
}

static uint64_t counter(struct membw device, unsigned index)
{
    unsigned offset = COUNTERS + 8 * index;
    uint64_t low = read_reg(device, offset);
    return low | ((uint64_t)read_reg(device, offset + 4) << 32);
}

struct membw_stats membw_finish(struct membw device)
{
    if (!device.base)
        return (struct membw_stats){0};
    write_reg(device, FINISH, 1);
    return (struct membw_stats){counter(device, 0), counter(device, 1), counter(device, 2),
                                counter(device, 3), counter(device, 4)};
}
