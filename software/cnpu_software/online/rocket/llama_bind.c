#include "llama_session.h"
#include "assets.h"

int llama_bind(const struct llama_assets *assets, const struct llama_segment *segment,
               const uint64_t values[SYMBOLS], unsigned core, struct image *image)
{
    uint32_t id = segment->roles[core];
    if (id >= assets->binding_count)
        return 2;
    const struct binding *binding = &assets->bindings[id];
    if (!binding->bytes || binding->offset % 64 || binding->offset > assets->program_bytes
            || binding->bytes > assets->program_bytes - binding->offset
            || binding->group > assets->group_count
            || binding->groups > assets->group_count - binding->group)
        return 2;
    const uint8_t *source = assets->programs + binding->offset;
    struct patch_state temporary = {0}, *state;
    image->bytes = binding->bytes;
    if (assets->scratch) {
        if (image->bytes > assets->scratch_stride || image->bytes % 8)
            return 2;
        image->data = assets->scratch + core * assets->scratch_stride;
        uint8_t *dest = __builtin_assume_aligned(image->data, 8);
        source = __builtin_assume_aligned(source, 8);
        for (unsigned i = 0; i < image->bytes; i += 8) {
            uint64_t word;
            __builtin_memcpy(&word, source + i, sizeof(word));
            __builtin_memcpy(dest + i, &word, sizeof(word));
        }
        state = &temporary;
    } else {
        image->data = assets->programs + binding->offset;
        state = &assets->states[id];
    }
    if (binding->private_end > PRIVATE_SPM_BYTES || binding->shared_end > LEASE_BYTES
            || binding->event_need > segment->event_count
            || patch_image(*image, assets->groups + binding->group, binding->groups, assets->relocations,
                           assets->relocation_bytes, state, values, LOAD | REQUEST | DYNAMIC) < 0)
        return 2;
    return 0;
}
