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

struct cfos_args;
int experiment_init(const struct cfos_args *args, struct report *report);
#ifdef CNPU_SERVE
struct experiment_assets {
    const uint8_t *weights;
    const uint8_t *programs;
    const uint8_t *relocations;
    const struct patch_group *patch_groups;
    const struct binding *bindings;
    const struct model *models;
    const struct segment *segments;
    const struct configuration *configurations;
    unsigned binding_count, config_count, segment_count;
    unsigned relocation_bytes, private_bytes, shared_bytes;
    const unsigned *configs;
};
int experiment_select(unsigned profile);
struct membw;
struct membw_stats;
int experiment_test(const struct cfos_args *args, unsigned capacity, unsigned *written,
                    struct membw device, unsigned rate, struct membw_stats *total);
struct online_result;
int experiment_placement(unsigned model, unsigned mask, unsigned bytes, unsigned offset,
                         unsigned event, unsigned event_budget, struct stream *stream);
struct vision_progress {
    unsigned next, lease_masks, last_yield, lease_changes;
    uint64_t first_lease, last_lease, started, bind, device, longest;
};
int experiment_start(unsigned i, struct stream stream, const void *input, unsigned slot,
                     struct vision_progress *progress);
/* 0: running, 1: complete, 2: yielded at an idle boundary, or CFOS_EXIT_DIRTY. */
int experiment_step(unsigned i, uint8_t *output, struct online_result *result, unsigned yield_stride);
int experiment_prepare(struct report *report);
unsigned experiment_private_limit(void);
int experiment_llama_segment(const struct image core[4], unsigned events, unsigned shared_bytes);
#endif

#endif
