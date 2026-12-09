#ifndef CNPU_ONLINE_H
#define CNPU_ONLINE_H

#include <stddef.h>
#include <stdint.h>

enum symbol { WEIGHTS, INPUT, WORK, OUTPUT, SHARED_BUS, SHARED_LOCAL, EVENT, SYMBOLS };
enum phase { LOAD = 0x05, REQUEST = 0x0a, DYNAMIC = 0x70 };
#define NONE UINT32_MAX

struct patch_group {
    uint32_t offset, count, symbol, reserved;
    uint64_t max_addend;
};

struct binding {
    uint32_t offset, bytes, group, groups, model, shared_end, event_need;
};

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
uint32_t merge_shared(uint8_t *out, size_t capacity, const struct image *images, unsigned count);

#endif
