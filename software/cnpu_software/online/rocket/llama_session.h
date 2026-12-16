#ifndef LLAMA_SESSION_H
#define LLAMA_SESSION_H

#include "cfos.h"
#include "runtime.h"

struct llama_segment {
    uint32_t event_count, roles[4];
};

struct llama_assets {
    const struct binding *bindings;
    const struct patch_group *groups;
    const uint8_t *relocations;
    uint8_t *programs;
    struct patch_state *states;
    unsigned binding_count, group_count, relocation_bytes, program_bytes;
    uint8_t *scratch;
    unsigned scratch_stride, private_bytes, shared_bytes;
};

int llama_bind(const struct llama_assets *assets, const struct llama_segment *segment,
               const uint64_t values[SYMBOLS], unsigned core, struct image *image);
int llama_start(uint64_t *shared);
int llama_lease(unsigned mask, unsigned events);
int llama_segment(const struct llama_assets *assets, const struct llama_segment *segment,
                  const uint64_t values[SYMBOLS], unsigned token);
uint32_t llama_greedy(const uint16_t *logits);
uint64_t llama_cycle(void);
void llama_fence(void);

#endif
