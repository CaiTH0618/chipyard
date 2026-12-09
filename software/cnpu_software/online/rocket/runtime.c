#include "runtime.h"

#include <string.h>

static uint64_t read_le(const uint8_t *p, unsigned width)
{
    uint64_t value = 0;
    for (unsigned i = 0; i < width; ++i)
        value |= (uint64_t)p[i] << (8 * i);
    return value;
}

static void write_le(uint8_t *p, uint64_t value, unsigned width)
{
    for (unsigned i = 0; i < width; ++i)
        p[i] = (uint8_t)(value >> (8 * i));
}

static unsigned width_of(unsigned symbol)
{
    return symbol == EVENT ? 2u : symbol == SHARED_LOCAL ? 4u : 8u;
}

int patch_image(struct image image, const struct patch_group *groups, unsigned count,
                const uint8_t *relocations, size_t relocation_bytes,
                struct patch_state *state, const uint64_t values[SYMBOLS], unsigned phases)
{
    unsigned changes = 0;
    int patches = 0;
    for (unsigned i = 0; i < count; ++i) {
        const struct patch_group *g = &groups[i];
        if (g->symbol >= SYMBOLS || g->reserved)
            return -1;
        unsigned bit = 1u << g->symbol;
        uint64_t base = values[g->symbol];
        if (!(phases & bit) || (state->valid & bit && state->values[g->symbol] == base))
            continue;
        unsigned width = width_of(g->symbol);
        uint64_t limit = width == 8 ? UINT64_MAX : (UINT64_C(1) << (8 * width)) - 1;
        if (base > limit || g->max_addend > limit - base || g->offset % 16
                || g->offset > relocation_bytes || g->count > (relocation_bytes - g->offset) / 16)
            return -1;
        const uint8_t *record = relocations + g->offset;
        for (unsigned j = 0; j < g->count; ++j, record += 16) {
            uint32_t site = read_le(record, 4);
            if (read_le(record + 4, 4) != g->symbol || site > image.bytes || width > image.bytes - site
                    || (g->symbol != EVENT && site % width) || read_le(record + 8, 8) > g->max_addend)
                return -1;
        }
        changes |= bit;
    }

    for (unsigned i = 0; i < count; ++i) {
        const struct patch_group *g = &groups[i];
        unsigned bit = 1u << g->symbol;
        if (!(changes & bit))
            continue;
        const uint8_t *record = relocations + g->offset;
        uint64_t base = values[g->symbol];
        unsigned width = width_of(g->symbol);
        for (unsigned j = 0; j < g->count; ++j, record += 16) {
            uint8_t *field = image.data + read_le(record, 4);
            uint64_t value = base + read_le(record + 8, 8);
            /* EVENT starts one byte into the instruction. */
            write_le(field, value, width);
        }
        state->values[g->symbol] = base;
        state->valid |= bit;
        patches += g->count;
    }
    return patches;
}
