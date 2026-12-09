#ifndef CNPU_EXPERIMENT_H
#define CNPU_EXPERIMENT_H

#include "runtime.h"

#define REPORT_MAGIC UINT64_C(0x34454e494c4e4f43)

struct model {
    uint32_t weight, work, input, output_bytes, logits_bytes;
};

struct segment {
    uint32_t shared, roles[4];
};

struct configuration {
    uint32_t model, start, count, core_count, lease_bytes, event_count;
};

struct stream {
    uint32_t config, mask, lease_offset, event_base;
};

struct scenario {
    struct stream phase[2][2];
    uint32_t warmup_iters, min_iters, switch_after, output[2];
};

struct report {
    uint64_t magic, run_id, load_cycles, total_cycles;
    uint32_t load_writes, done, error, failed_case, status, cause, member, subprogram, pc, failed_phase;
};

struct segment_timing {
    uint64_t bind_cycles, lease_cycles, submit_cycles, device_cycles, ack_cycles, patch_writes;
    uint32_t mask;
};

struct stream_report {
    uint64_t completed_iters, completed_segs, first_done_cycle, last_done_cycle, hash_mismatches;
};

struct window_report {
    uint64_t window_cycles, device_cycles, bind_cycles, lease_cycles, submit_cycles, ack_cycles;
    uint64_t window_segments, patch_writes;
    struct stream_report stream[2];
};

struct scenario_report {
    struct window_report window, phase[2];
    uint64_t switch_bind_cycles, switch_lease_cycles, switch_submit_cycles, switch_ack_cycles;
    uint64_t switch_patch_writes, switch_old_segments;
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

_Static_assert(sizeof(struct model) == 20 && sizeof(struct patch_group) == 24
               && sizeof(struct binding) == 32, "asset ABI");
_Static_assert(sizeof(struct segment) == 20 && sizeof(struct configuration) == 24
               && sizeof(struct scenario) == 84, "scenario ABI");
_Static_assert(sizeof(struct report) == 72 && sizeof(struct window_report) == 144
               && sizeof(struct scenario_report) == 480, "report ABI");

#endif
