#ifndef CNPU_EXPERIMENT_H
#define CNPU_EXPERIMENT_H

#include "runtime.h"

struct segment_timing {
    uint64_t bind_cycles, lease_cycles, submit_cycles, device_cycles, ack_cycles, patch_writes;
    uint32_t mask;
};

struct cursor {
    uint32_t seg;
    uint64_t hash;
    int has_hash;
    int whole_window, whole_phase;
};

static inline int advance(struct cursor *cursor, unsigned segments)
{
    if (++cursor->seg < segments)
        return 0;
    cursor->seg = 0;
    return 1;
}

static inline void complete(struct stream_report *out, int *whole, uint64_t now)
{
    /* A wrap from an iteration already in progress at window entry is partial. */
    if (*whole) {
        if (!out->completed_iters++)
            out->first_done_cycle = now;
        out->last_done_cycle = now;
    }
    *whole = 1;
}

#endif
