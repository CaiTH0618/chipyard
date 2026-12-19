#include "serve_wire.h"
#include "experiment.h"
#include "llama_session.h"
#include "serve_llama.h"
#include "serve_llama_attention.h"
#include "assets.h"
#include <string.h>

#include "serve_registry.h"

struct serve_llama_request { uint32_t prefix, rows, score; };
enum {
    SERVE_LLAMA_CONTEXT = 1024, SERVE_LLAMA_SESSIONS = 2, SERVE_LLAMA_WORK = 128u << 20,
    SERVE_LLAMA_CHUNK = LLAMA_WINDOW_COUNT, SERVE_LLAMA_LAYERS = LLAMA_LAYER_COUNT,
    SERVE_LLAMA_CACHE_PITCH = 1024, SERVE_LLAMA_ROPE_PITCH = 256, SERVE_LLAMA_BOS = 128000,
};
#define llama_windows (asset_base + registry.llama.windows.offset)
#define llama_weights ((uint8_t *)asset_base + registry.llama.weights.offset)
#define resident_windows registry.llama.rows
#define attention_offsets registry.llama.attention
#if CNPU_SHAPED_MXU
static _Alignas(64) uint8_t packed_keys[SERVE_LLAMA_SESSIONS + 1][SERVE_LLAMA_LAYERS][LLAMA_PACKED_K_BYTES];
static unsigned packed_through[SERVE_LLAMA_SESSIONS + 1][SERVE_LLAMA_LAYERS];
#endif
_Alignas(64) static uint8_t work[SERVE_LLAMA_SESSIONS + 1][SERVE_LLAMA_WORK];
_Alignas(64) static uint8_t input[SERVE_LLAMA_CHUNK * 4096];
_Alignas(64) static uint16_t logits[128256];
_Alignas(64) static uint8_t scratch[4][12u << 20];
static struct patch_group groups[4096];
static unsigned committed[SERVE_LLAMA_SESSIONS + 1];
static uint64_t cycle(void)
{
    uint64_t value;
    asm volatile("rdcycle %0" : "=r"(value) :: "memory");
    return value;
}

struct llama_timing { uint64_t total, relocate, prepare, device, longest; };
_Static_assert(sizeof(struct llama_timing) == 40, "Llama timing wire layout");
/* Only one chat turn owns the Llama buffers. Interleaved vision work uses
   separate buffers, so pausing at a residual boundary cannot overwrite them. */
static struct {
    struct serve_llama_request window;
    struct llama_timing timing;
    struct image attention[4];
    uint32_t tokens[SERVE_LLAMA_CONTEXT];
    uint64_t started;
    unsigned session, before, rows, budget, offset, produced, next;
} turn;

int serve_llama_rewind(unsigned session, unsigned prefix)
{
    if (session >= SERVE_LLAMA_SESSIONS || prefix > committed[session])
        return 10;
    committed[session] = prefix;
    return 0;
}

static int prepare_window(const uint32_t *tokens, unsigned rows, unsigned score)
{
    const uint8_t *llama_embedding_address = asset_base + registry.llama.embedding.offset;
    uint64_t start = cycle();
    unsigned prefix = committed[turn.session];
    turn.window = (struct serve_llama_request){prefix, rows, score};
    turn.next = 0;
    int error = llama_attention_prepare(prefix, rows,
                                         (uintptr_t)llama_windows + registry.llama.lut, turn.attention);
    if (error)
        return error;
    for (unsigned i = 0; i < rows; ++i)
        memcpy(input + i * 4096u, llama_embedding_address + tokens[i] * 4096u, 4096u);
    const struct resident_window *window = &resident_windows[rows - 1];
    if (window->groups > sizeof(groups) / sizeof(groups[0]) || window->segments != 3 * SERVE_LLAMA_LAYERS + 1)
        return 10;
    const struct llama_segment *segments = (const void *)(llama_windows + window->tables);
    const struct binding *bindings = (const void *)(segments + window->segments);
    memcpy(groups, bindings + window->bindings, window->groups * sizeof(groups[0]));
    memcpy(llama_weights + registry.llama.weight_bytes, llama_windows + window->constants, window->constant_bytes);
    turn.timing.prepare += cycle() - start;
    return 0;
}

static int run_static(unsigned i)
{
    unsigned session = turn.session;
    const struct serve_llama_request *request = &turn.window;
    const struct resident_window *window = &resident_windows[request->rows - 1];
    const struct llama_segment *segments = (const void *)(llama_windows + window->tables);
    const struct binding *bindings = (const void *)(segments + window->segments);
    const struct llama_assets assets = {
        .bindings = bindings, .groups = groups, .relocations = llama_windows + window->relocations,
        .programs = (uint8_t *)llama_windows + window->programs, .binding_count = window->bindings,
        .group_count = window->groups, .relocation_bytes = window->relocation_bytes,
        .program_bytes = window->program_bytes, .scratch = scratch[0], .scratch_stride = sizeof(scratch[0]),
        .private_bytes = experiment_private_limit(), .shared_bytes = registry.llama.shared_bytes,
    };
    const uint64_t values[SYMBOLS] = {
        [WEIGHTS] = (uintptr_t)llama_weights, [WORK] = (uintptr_t)work[session],
        [INPUT] = (uintptr_t)input, [OUTPUT] = (uintptr_t)logits, [SHARED_BUS] = SHARED_BASE,
        [KV_APPEND] = (uintptr_t)work[session] + request->prefix * SERVE_LLAMA_CACHE_PITCH,
        [ROPE] = (uintptr_t)llama_windows + registry.llama.rope + request->prefix * SERVE_LLAMA_ROPE_PITCH,
    };
    struct image core[4];
    uint64_t start = cycle();
    for (unsigned role = 0; role < 4; ++role)
        if (llama_bind(&assets, &segments[i], values, role, &core[role]))
            return 10;
    turn.timing.relocate += cycle() - start;
    start = cycle();
    int error = experiment_llama_segment(core, segments[i].event_count, registry.llama.shared_bytes);
    turn.timing.device += cycle() - start;
    return error;
}

static int start_turn(unsigned session, const uint32_t *packet, unsigned count)
{
    uint64_t start = cycle();
    if (session > SERVE_LLAMA_SESSIONS || count < 2 || count > SERVE_LLAMA_CONTEXT + 1)
        return 10;
    unsigned budget = packet[0], before = committed[session], rows = count - 1 + !before;
    if (!budget || budget > SERVE_LLAMA_CONTEXT || before + rows + budget > SERVE_LLAMA_CONTEXT)
        return 10;
    if (!before)
        turn.tokens[0] = SERVE_LLAMA_BOS;
    for (unsigned i = 1; i < count; ++i) {
        if (packet[i] >= VOCAB)
            return 10;
        turn.tokens[i - !!before] = packet[i];
    }
    turn.started = start;
    turn.session = session;
    turn.before = before;
    turn.rows = rows;
    turn.budget = budget;
    turn.offset = turn.produced = turn.window.rows = 0;
    turn.timing = (struct llama_timing){0};
    return 0;
}

int serve_llama_start(unsigned session, const uint32_t *packet, unsigned count)
{
    return session < SERVE_LLAMA_SESSIONS ? start_turn(session, packet, count) : 10;
}

int serve_llama_step(uint32_t *output, uint32_t *bytes, unsigned *boundary)
{
    int error;
    if (!turn.window.rows) {
        unsigned length = turn.rows - turn.offset;
        if (length > SERVE_LLAMA_CHUNK)
            length = SERVE_LLAMA_CHUNK;
        error = prepare_window(turn.tokens + turn.offset, length, turn.offset + length == turn.rows);
        if (error)
            goto failed;
        turn.offset += length;
    }
    unsigned layer = turn.next / 2;
    unsigned index = layer * 3;
    uint64_t started = cycle();
    if (layer == SERVE_LLAMA_LAYERS || turn.next % 2) {
        error = run_static(index + (turn.next % 2 ? 2 : 0));
    } else {
        error = run_static(index);
        if (!error) {
            uint64_t start = cycle();
#if CNPU_SHAPED_MXU
            llama_attention_bind_cached((uintptr_t)work[turn.session], attention_offsets[layer],
                                        packed_keys[turn.session][layer], &packed_through[turn.session][layer]);
#else
            llama_attention_bind((uintptr_t)work[turn.session], attention_offsets[layer]);
#endif
            turn.timing.relocate += cycle() - start;
            start = cycle();
            error = experiment_llama_segment(turn.attention, 0, registry.llama.shared_bytes);
            turn.timing.device += cycle() - start;
        }
        if (!error)
            error = run_static(index + 1);
    }
    if (error)
        goto failed;
    uint64_t elapsed = cycle() - started;
    if (elapsed > turn.timing.longest)
        turn.timing.longest = elapsed;
    *boundary = ++turn.next;
    if (turn.next < 2 * SERVE_LLAMA_LAYERS + turn.window.score)
        return 0;
    *boundary = 0; /* Complete prefill batch or decode step. */
    unsigned token = turn.window.score ? llama_greedy(logits) : NONE;
    if (turn.window.score && token == NONE) {
        error = 10;
        goto failed;
    }
    committed[turn.session] += turn.window.rows;
    turn.window.rows = 0;
    if (turn.offset < turn.rows)
        return 0;
    if (turn.produced < turn.budget && token != registry.llama.eos) {
        output[2 + turn.produced++] = token;
        error = prepare_window(&token, 1, 1);
        if (error)
            goto failed;
        return 0;
    }
    output[0] = turn.before;
    output[1] = committed[turn.session];
    *bytes = (2 + turn.produced) * sizeof(uint32_t);
    turn.timing.total = cycle() - turn.started;
    memcpy((uint8_t *)output + *bytes, &turn.timing, sizeof(turn.timing));
    *bytes += sizeof(turn.timing);
    return 0;
failed:
    committed[turn.session] = turn.before;
    return error;
}

static uint64_t kv_hash(unsigned session, unsigned prefix)
{
    uint64_t hash = UINT64_C(0xcbf29ce484222325);
    for (unsigned layer = 0; layer < SERVE_LLAMA_LAYERS; ++layer)
        for (unsigned kv = 1; kv <= 2; ++kv) {
            const uint8_t *base = work[session] + attention_offsets[layer][kv];
            for (unsigned i = 0; i < prefix * SERVE_LLAMA_CACHE_PITCH; ++i)
                hash = (hash ^ base[i]) * UINT64_C(0x100000001b3);
        }
    return hash;
}

int serve_llama_test(const uint32_t *packet, unsigned words, uint8_t *output,
                     unsigned capacity, unsigned *bytes)
{
    if (!words || !packet[0] || packet[0] > 8)
        return 10;
    unsigned turns = *packet++, cursor = 0;
    --words;
    const unsigned session = SERVE_LLAMA_SESSIONS;
    committed[session] = 0;
    for (unsigned i = 0; i < turns; ++i) {
        if (words < 2 || packet[0] > 3 || packet[1] > words - 2 || packet[1] < 2)
            return 10;
        unsigned flags = packet[0], count = packet[1], budget = packet[2];
        if (!budget || budget > SERVE_LLAMA_CONTEXT)
            return 10;
        unsigned logits_bytes = (flags & 2) ? sizeof(logits) : 0;
        if (capacity - cursor < 32 + (budget + 2) * sizeof(uint32_t)
                + sizeof(struct llama_timing) + logits_bytes)
            return 10;
        if (flags & 1)
            committed[session] = 0;
        unsigned before = committed[session], reply_bytes = 0;
        uint64_t old_hash = kv_hash(session, before);
        int error = start_turn(session, packet + 2, count);
        if (error)
            return error;
        uint8_t *out = output + cursor;
        while (!reply_bytes) {
            if (serve_test_cancelled()) {
                committed[session] = 0;
                return SERVE_CANCELLED;
            }
            unsigned boundary;
            error = serve_llama_step((void *)(out + 32), &reply_bytes, &boundary);
            if (error)
                return error;
        }
        if (old_hash != kv_hash(session, before))
            return 10;
        uint64_t hashes[] = {old_hash, kv_hash(session, committed[session])};
        uint32_t header[] = {reply_bytes, logits_bytes, 0, 0};
        memcpy(out, header, sizeof(header));
        memcpy(out + sizeof(header), hashes, sizeof(hashes));
        if (logits_bytes)
            memcpy(out + 32 + reply_bytes, logits, logits_bytes);
        cursor += 32 + reply_bytes + logits_bytes;
        packet += 2 + count;
        words -= 2 + count;
    }
    *bytes = cursor;
    return words ? 10 : 0;
}
