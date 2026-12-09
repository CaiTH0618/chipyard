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

uint32_t merge_shared(uint8_t *out, size_t capacity, const struct image *images, unsigned count)
{
    uint32_t ends[2], entries[2];
    unsigned total_entries = 0;
    uint64_t code_bytes = 0, data_bytes = 0;
    if (!count || count > 2)
        return 0;
    for (unsigned i = 0; i < count; ++i) {
        const struct image *image = &images[i];
        const uint8_t *data = image->data;
        if (image->bytes < 32 || memcmp(data, "CNPU", 4) || read_le(data + 4, 2) != 2
                || read_le(data + 8, 4) != 16 || read_le(data + 12, 4))
            return 0;
        unsigned n = read_le(data + 6, 2), kinds = 0;
        if (!n || n > 2 || image->bytes < 16 + n * 16)
            return 0;
        uint32_t end = 16 + n * 16;
        for (unsigned j = 0; j < n; ++j) {
            const uint8_t *entry = data + 16 + j * 16;
            unsigned kind = read_le(entry, 2), bytes = read_le(entry + 8, 4);
            if ((kind != 1 && kind != 4) || kinds & (1u << kind)
                    || read_le(entry + 2, 2) || read_le(entry + 4, 4) != end
                    || !bytes || bytes % 8 || bytes > image->bytes - end || read_le(entry + 12, 4))
                return 0;
            kinds |= 1u << kind;
            end += bytes;
            code_bytes += bytes;
        }
        ends[i] = end;
        entries[i] = n;
        total_entries += n;
        data_bytes += image->bytes - end;
    }
    uint64_t size = 16 + 16 * total_entries + code_bytes + data_bytes;
    if (size > capacity || size > UINT32_MAX)
        return 0;

    memcpy(out, images[0].data, 16);
    write_le(out + 6, total_entries, 2);
    uint32_t code = 16 + 16 * total_entries;
    uint32_t descriptors = code + code_bytes;
    unsigned index = 0;
    for (unsigned i = 0; i < count; ++i) {
        const uint8_t *data = images[i].data;
        unsigned directory_base = index;
        for (unsigned j = 0; j < entries[i]; ++j, ++index) {
            const uint8_t *entry = data + 16 + j * 16;
            uint8_t *dst_entry = out + 16 + index * 16;
            uint32_t start = read_le(entry + 4, 4), bytes = read_le(entry + 8, 4);
            memcpy(dst_entry, entry, 16);
            write_le(dst_entry + 2, i, 2);
            write_le(dst_entry + 4, code, 4);
            for (unsigned k = start; k < start + bytes; k += 8, code += 8) {
                uint64_t word = read_le(data + k, 8);
                unsigned op = word & 255;
                if (op == 0x10) {
                    unsigned producer = (word >> 8) & 65535;
                    if (producer >= entries[i])
                        return 0;
                    word += (uint64_t)directory_base << 8;
                } else if (op >= 0x20 && op <= 0x24) {
                    uint64_t offset = word >> 8;
                    unsigned extent = 16 + (op - 0x20) * 8;
                    if (offset < ends[i] || offset % 8 || offset + extent > images[i].bytes)
                        return 0;
                    word = (uint64_t)op | ((descriptors + offset - ends[i]) << 8);
                }
                write_le(out + code, word, 8);
            }
        }
        memcpy(out + descriptors, data + ends[i], images[i].bytes - ends[i]);
        descriptors += images[i].bytes - ends[i];
    }
    return size;
}
