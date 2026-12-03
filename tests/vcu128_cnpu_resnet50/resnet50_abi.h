#ifndef RESNET50_ABI_H
#define RESNET50_ABI_H

#include <stdint.h>

struct request {
    uint8_t magic[8];
    uint32_t samples, debug;
};

struct report {
    uint8_t magic[8];
    uint64_t run_id, group_cycles, elapsed_cycles;
    uint32_t samples, completed, groups, error, status, cause, member, subprogram, pc;
    uint32_t failed_sample, failed_operation, debug;
};

_Static_assert(sizeof(struct request) == 16, "request ABI");
_Static_assert(sizeof(struct report) == 80, "report ABI");

#endif
