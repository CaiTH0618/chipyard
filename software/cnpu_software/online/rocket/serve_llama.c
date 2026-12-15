#include "experiment.h"
#include "llama_session.h"
#include "serve_llama.h"
#include "assets.h"
#include <string.h>

#if SERVE_HAS_LLAMA

struct resident_window {
    uint32_t prefix, rows, score, segments, bindings, groups, relocation_bytes, program_bytes,
             constant_bytes, tables, relocations, programs, constants;
};
#include "serve_llama_assets.h"

extern const uint8_t llama_windows[];
extern uint8_t llama_weights[];
_Alignas(64) static uint8_t work[SERVE_LLAMA_SESSIONS][SERVE_LLAMA_WORK];
_Alignas(64) static uint8_t input[32 * 4096];
_Alignas(64) static uint16_t logits[128256];
_Alignas(64) static uint8_t scratch[4][12u << 20];
static struct patch_group groups[4096];
static unsigned committed[SERVE_LLAMA_SESSIONS];

void *serve_llama_input(void)
{
    return input;
}

int serve_llama_rewind(unsigned session, unsigned prefix)
{
    if (session >= SERVE_LLAMA_SESSIONS || prefix > committed[session])
        return 10;
    committed[session] = prefix;
    return 0;
}

int serve_llama_window(unsigned session, const struct serve_llama_request *request,
                       struct serve_llama_reply *reply)
{
    if (session >= SERVE_LLAMA_SESSIONS || request->prefix != committed[session]
            || request->score > 1 || !request->rows || request->rows > SERVE_LLAMA_CONTEXT - request->prefix)
        return 10;
    unsigned index;
    if (request->rows == 1)
        index = request->prefix * 2 + request->score;
    else if (request->rows == 32 && request->prefix == 0)
        index = SERVE_LLAMA_CONTEXT * 2 + request->score;
    else
        return 10;

    const struct resident_window *window = &resident_windows[index];
    const struct llama_segment *segments = (const void *)(llama_windows + window->tables);
    const struct binding *bindings = (const void *)(segments + window->segments);
    memcpy(groups, bindings + window->bindings, window->groups * sizeof(groups[0]));
    const struct llama_assets assets = {
        .bindings = bindings, .groups = groups, .relocations = llama_windows + window->relocations,
        .programs = (uint8_t *)llama_windows + window->programs, .binding_count = window->bindings,
        .group_count = window->groups, .relocation_bytes = window->relocation_bytes,
        .program_bytes = window->program_bytes, .scratch = scratch[0], .scratch_stride = sizeof(scratch[0]),
    };
    uint8_t *constants = llama_weights + SERVE_LLAMA_WEIGHT_BYTES;
    for (unsigned i = 0; i < window->constant_bytes; ++i)
        constants[i] = llama_windows[window->constants + i];
    const uint64_t values[SYMBOLS] = {
        [WEIGHTS] = (uintptr_t)llama_weights, [WORK] = (uintptr_t)work[session],
        [INPUT] = (uintptr_t)input, [OUTPUT] = (uintptr_t)logits, [SHARED_BUS] = SHARED_BASE,
    };
    for (unsigned i = 0; i < window->segments; ++i) {
        struct image core[4];
        for (unsigned role = 0; role < 4; ++role) {
            unsigned id = segments[i].roles[role];
            if (id >= window->bindings || bindings[id].private_end > 128u * 1024u
                    || llama_bind(&assets, &segments[i], values, role, &core[role]))
                return 10;
        }
        int error = experiment_llama_segment(core, segments[i].event_count);
        if (error)
            return error;
    }
    unsigned token = request->score ? llama_greedy(logits) : NONE;
    if (request->score && token == NONE)
        return 10;
    committed[session] += request->rows;
    *reply = (struct serve_llama_reply){committed[session], token};
    return 0;
}
#endif
