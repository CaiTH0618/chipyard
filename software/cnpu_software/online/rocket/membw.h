#ifndef CNPU_MEMBW_H
#define CNPU_MEMBW_H

#include <stdint.h>

struct membw {
    uintptr_t base;
    uint32_t max;
};

struct membw_stats {
    uint64_t cycles, read_bytes, write_bytes, read_limited_cycles, write_limited_cycles;
};

struct membw membw_discover(const void *dtb);
uint32_t membw_rate(struct membw device);
int membw_set(struct membw device, uint32_t rate);
struct membw_stats membw_finish(struct membw device);

#endif
