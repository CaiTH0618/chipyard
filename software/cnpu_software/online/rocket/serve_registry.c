#include "cfos.h"
#include "assets.h"
#include "serve_registry.h"
#include "serve_wire.h"
#include "llama_session.h"

extern const uint8_t __cfos_image_end[];
struct registry_plan registry;
struct experiment_assets profiles[PROFILE_CAPACITY];
const uint8_t *asset_base;
_Static_assert(sizeof(struct registry_plan) == 3640, "startup descriptor ABI");

static int span_ok(struct asset_span span, uint64_t minimum)
{
    return !(span.offset & 63) && span.offset <= registry.bytes
        && span.bytes <= registry.bytes - span.offset && span.bytes >= minimum;
}

int registry_vision(unsigned model, unsigned profile)
{
    return model < registry.vision_count && profile < registry.profile_count
        && (registry.entries[model].profile_mask & (1u << profile));
}

unsigned registry_missing(unsigned profile)
{
    unsigned bit = 1u << profile;
    unsigned mask = 0;
    for (unsigned i = 0; i < registry.vision_count; ++i)
        if (registry.entries[i].profile_mask && !registry_vision(i, profile))
            mask |= 1u << i;
    if (registry.llama.profiles && !(registry.llama.profiles & bit))
        mask |= 1u << VISION_CAPACITY;
    return mask;
}

static int range_ok(unsigned offset, uint64_t length, uint64_t capacity)
{
    return offset <= capacity && length <= capacity - offset;
}

static int profile_load(unsigned index)
{
    const struct profile_record *p = &registry.profiles[index];
    const struct asset_span *s = p->spans;
    if (!p->private_bytes || p->private_bytes > PRIVATE_CAPACITY || !p->shared_bytes
            || p->shared_bytes > SHARED_CAPACITY || p->shared_bytes % 256
            || !span_ok(s[0], 1) || !span_ok(s[1], 1) || !span_ok(s[2], 0)
            || !span_ok(s[3], 0) || !span_ok(s[4], (uint64_t)p->binding_count * sizeof(struct binding))
            || !span_ok(s[5], (uint64_t)registry.vision_count * sizeof(struct model))
            || !span_ok(s[6], (uint64_t)p->segment_count * sizeof(struct segment))
            || !span_ok(s[7], (uint64_t)p->config_count * sizeof(struct configuration))
            || s[2].bytes > UINT32_MAX)
        return 0;
    struct experiment_assets *a = &profiles[index];
    *a = (struct experiment_assets){
        .weights = asset_base + s[0].offset, .programs = asset_base + s[1].offset,
        .relocations = asset_base + s[2].offset, .patch_groups = (const void *)(asset_base + s[3].offset),
        .bindings = (const void *)(asset_base + s[4].offset), .models = (const void *)(asset_base + s[5].offset),
        .segments = (const void *)(asset_base + s[6].offset),
        .configurations = (const void *)(asset_base + s[7].offset), .binding_count = p->binding_count,
        .config_count = p->config_count, .segment_count = p->segment_count, .private_bytes = p->private_bytes,
        .shared_bytes = p->shared_bytes, .relocation_bytes = s[2].bytes, .configs = p->configs,
    };
    for (unsigned i = 0; i < a->binding_count; ++i) {
        const struct binding *b = &a->bindings[i];
        if (b->model >= registry.vision_count || b->bytes > MAX_IMAGE_BYTES
                || !range_ok(b->offset, b->bytes, s[1].bytes)
                || !range_ok(b->group, b->groups, s[3].bytes / sizeof(struct patch_group)))
            return 0;
    }
    for (unsigned i = 0; i < a->config_count; ++i) {
        const struct configuration *c = &a->configurations[i];
        if (c->model >= registry.vision_count || !c->core_count || c->core_count > 4 || !c->count
                || c->lease_bytes > a->shared_bytes || c->event_count > GLOBAL_EVENTS
                || !range_ok(c->start, c->count, a->segment_count))
            return 0;
    }
    for (unsigned i = 0; i < registry.vision_count; ++i) {
        if (!registry_vision(i, index))
            continue;
        const struct model *m = &a->models[i];
        if (p->configs[i] >= a->config_count || m->weight >= s[0].bytes
                || m->work >= WORK_BYTES || m->output_bytes > LOGITS_STRIDE || m->logits_bytes > m->output_bytes)
            return 0;
        const struct configuration *c = &a->configurations[p->configs[i]];
        if (c->model != i || c->core_count != 4 || c->lease_bytes != a->shared_bytes)
            return 0;
    }
    return 1;
}

int registry_boot(const struct cfos_args *args)
{
    uint64_t end = (uintptr_t)__cfos_image_end;
    uint64_t io_end = (uintptr_t)args->input + args->input_size;
    if (io_end > end)
        end = io_end;
    io_end = (uintptr_t)args->output + args->output_size;
    if (io_end > end)
        end = io_end;
    end = (end + 63) & ~UINT64_C(63);
    if (end >= args->memory_end)
        return 1;
    const uint64_t offer[] = {SERVE_MAGIC, end, args->memory_end - end};
    if (cfos_write(offer, sizeof(offer)) != sizeof(offer)
            || cfos_read(&registry, sizeof(registry)) != sizeof(registry))
        return 1;
    if (registry.target != TARGET_CONTRACT_TAG || registry.bytes > offer[2]
            || !registry.profile_count || registry.profile_count > PROFILE_CAPACITY
            || registry.vision_count > VISION_CAPACITY)
        return 1;
    asset_base = (const void *)(uintptr_t)end;
    unsigned mask = (1u << registry.profile_count) - 1;
    unsigned count = !!registry.llama.profiles;
    for (unsigned i = 0; i < registry.vision_count; ++i) {
        const struct model_record *m = &registry.entries[i];
        if ((m->profile_mask & ~mask) || (m->profile_mask && (!m->input_bytes || m->input_bytes > INPUT_BYTES)))
            return 1;
        count += !!m->profile_mask;
    }
    if (!count || registry_missing(0))
        return 1;
    const struct llama_record *l = &registry.llama;
    if (l->profiles) {
        if ((l->profiles & ~mask) || l->eos >= VOCAB || !span_ok(l->weights, l->weight_bytes)
                || !span_ok(l->embedding, UINT64_C(4096) * VOCAB)
                || !span_ok(l->windows, 1) || !range_ok(l->rope, 1024 * 256, l->windows.bytes)
                || !range_ok(l->lut, 1056, l->windows.bytes))
            return 1;
        for (unsigned i = 0; i < LLAMA_WINDOW_COUNT; ++i) {
            const struct resident_window *w = &l->rows[i];
            if (w->segments != 49 || w->groups > 4096 || (w->tables & 63)
                    || !range_ok(w->tables, sizeof(struct llama_segment) * (uint64_t)w->segments
                                 + sizeof(struct binding) * (uint64_t)w->bindings
                                 + sizeof(struct patch_group) * (uint64_t)w->groups,
                                 l->windows.bytes)
                    || !range_ok(w->relocations, w->relocation_bytes, l->windows.bytes)
                    || !range_ok(w->programs, w->program_bytes, l->windows.bytes)
                    || !range_ok(w->constants, w->constant_bytes, l->windows.bytes)
                    || w->constant_bytes > l->weights.bytes - l->weight_bytes)
                return 1;
        }
    }
    if (!span_ok(registry.membw, 1))
        return 1;
    for (unsigned i = 0; i < registry.profile_count; ++i)
        if (!profile_load(i) || ((l->profiles & (1u << i))
                && (profiles[i].private_bytes < (128u << 10) || l->shared_bytes > profiles[i].shared_bytes
                    || l->shared_bytes % 256)))
            return 1;
    return 0;
}

const uint8_t *registry_membw(uint64_t *bytes)
{
    *bytes = registry.membw.bytes;
    return asset_base + registry.membw.offset;
}
