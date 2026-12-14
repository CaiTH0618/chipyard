#include "cfos.h"
#include "cnpu_mmio.h"
#include "llama_session.h"
#include "assets.h"

#ifndef DIAGNOSTICS
#define DIAGNOSTICS 0
#endif

struct window {
    uint32_t start, count, input, expected, prefix, append;
};

extern const struct window windows[];
extern const struct llama_segment segments[];
extern const struct binding bindings[];
extern const struct patch_group groups[];
extern const uint8_t weights[], relocations[];
extern uint8_t programs[];

_Alignas(64) static uint8_t work[WORK_BYTES];
_Alignas(64) static uint16_t logits[VOCAB];
static struct patch_state states[BINDING_COUNT];
#if DIAGNOSTICS
struct diagnostic {
    uint64_t cycles, cache_before, cache_after;
    uint32_t token, committed;
};

_Static_assert(sizeof(struct diagnostic) == 32, "Host diagnostic wire size");

static uint64_t cache_digest(unsigned prefix)
{
    uint64_t hash = UINT64_C(14695981039346656037);
    unsigned span = KV_TOKENS * CACHE_PITCH;
    const volatile uint8_t *cache = work;
    for (unsigned layer = 0; layer < KV_PLANES; ++layer)
        for (unsigned i = 0; i < prefix * CACHE_PITCH; ++i)
            hash = (hash ^ cache[layer * span + i]) * UINT64_C(1099511628211);
    return hash;
}
#endif

int cfos_entry(const struct cfos_args *args)
{
    if (args->rank || args->active_harts != 1 || args->input_size != INPUT_BYTES
            || args->output_size != OUTPUT_BYTES || !args->input || !args->output)
        return 5;
    uint64_t shared;
    int start_status = llama_start(&shared);
    if (start_status)
        return start_status;
    const struct llama_assets assets = {
        bindings, groups, relocations, programs, states,
        BINDING_COUNT, GROUP_COUNT, RELOCATION_BYTES, PROGRAM_BYTES, 0, 0
    };
#if DIAGNOSTICS
    struct diagnostic *result = args->output;
    uint16_t *logits_out = (uint16_t *)(result + WINDOW_COUNT);
#else
    uint32_t *result = args->output;
#endif
    unsigned token = 0, committed = 0;
    int status = 0;
    for (unsigned i = 0; i < WINDOW_COUNT && !status; ++i) {
        const struct window *window = &windows[i];
        if (window->prefix != committed || !window->append || window->append > KV_TOKENS - committed
                || window->start > SEGMENT_COUNT || window->count > SEGMENT_COUNT - window->start
                || window->input > INPUT_BYTES
                || window->append > (INPUT_BYTES - window->input) / INPUT_PITCH) {
            status = 7;
            break;
        }
        const uint64_t values[SYMBOLS] = {
            [WEIGHTS] = (uintptr_t)weights,
            [WORK] = (uintptr_t)work,
            [INPUT] = (uintptr_t)args->input + window->input,
            [OUTPUT] = (uintptr_t)logits,
            [SHARED_BUS] = shared,
        };
#if DIAGNOSTICS
        result[i].cache_before = cache_digest(committed);
        uint64_t start = llama_cycle();
#endif
        for (unsigned j = 0; j < window->count && !status; ++j)
            status = llama_segment(&assets, &segments[window->start + j], values, ++token);
        if (!status) {
            llama_fence();
            uint32_t candidate = window->expected == NONE ? NONE : llama_greedy(logits);
#if DIAGNOSTICS
            result[i].cycles = llama_cycle() - start;
            result[i].cache_after = cache_digest(committed);
            result[i].token = candidate;
            if (window->expected != NONE)
                for (unsigned j = 0; j < VOCAB; ++j)
                    *logits_out++ = logits[j];
            if (result[i].cache_before != result[i].cache_after)
                status = 9;
#else
            result[i] = candidate;
#endif
            if (!status && candidate != window->expected)
                status = 8;
            if (!status)
                committed += window->append;
#if DIAGNOSTICS
            result[i].committed = committed;
#endif
        }
    }
    if (status == CFOS_EXIT_DIRTY || llama_lease(0, 0))
        return CFOS_EXIT_DIRTY;
    return status;
}
