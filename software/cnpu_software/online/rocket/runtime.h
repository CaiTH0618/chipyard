#ifndef CNPU_ONLINE_H
#define CNPU_ONLINE_H

#include <stddef.h>
#include <stdint.h>
#include "cnpu_wire.h"

enum symbol { WEIGHTS, INPUT, WORK, OUTPUT, SHARED_BUS, SHARED_LOCAL, EVENT, KV_APPEND, ROPE, SYMBOLS };
enum phase {
    LOAD = (1 << WEIGHTS) | (1 << WORK),
    REQUEST = (1 << INPUT) | (1 << OUTPUT),
    DYNAMIC = (1 << SHARED_BUS) | (1 << SHARED_LOCAL) | (1 << EVENT),
    LLAMA_WINDOW = (1 << KV_APPEND) | (1 << ROPE),
};
#define NONE UINT32_MAX

struct patch_state {
    uint64_t values[SYMBOLS];
    unsigned valid;
};

struct image {
    uint8_t *data;
    uint32_t bytes;
};

int patch_image(struct image image, const struct patch_group *groups, unsigned count,
                const uint8_t *relocations, size_t relocation_bytes,
                struct patch_state *state, const uint64_t values[SYMBOLS], unsigned phases);

#endif
