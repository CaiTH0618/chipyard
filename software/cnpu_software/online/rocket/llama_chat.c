#include "llama_session.h"
#include "llama_chat_wire.h"
#include "assets.h"

extern uint8_t weights[];

_Alignas(64) static uint8_t work[WORK_BYTES], input[CHAT_ROWS * INPUT_PITCH];
_Alignas(64) static uint16_t logits[VOCAB];
_Alignas(64) static uint8_t programs[CHAT_PROGRAM_BYTES], relocations[CHAT_RELOC_BYTES];
static struct llama_segment segments[CHAT_SEGMENTS];
static struct binding bindings[CHAT_BINDINGS];
static struct patch_group groups[CHAT_GROUPS];
_Alignas(64) static uint8_t instances[4][CHAT_PROGRAM_BYTES];

static int read_all(void *data, uint64_t size)
{
    uint8_t *cursor = data;
    uint64_t total = 0;
    while (total < size) {
        long count = cfos_read(cursor + total, size - total);
        if (count <= 0)
            return count == 0 && total == 0 ? 0 : -1;
        total += count;
    }
    return 1;
}

static int write_reply(const struct chat_reply *reply)
{
    const uint8_t *cursor = (const uint8_t *)reply;
    unsigned size = sizeof(*reply);
    while (size) {
        long count = cfos_write(cursor, size);
        if (count <= 0)
            return -1;
        cursor += count;
        size -= count;
    }
    return 0;
}

static int valid_sizes(const struct chat_request *req)
{
    return req->rows && req->rows <= CHAT_ROWS && req->score <= 1
        && req->segments == CHAT_LAYERS + req->score
        && req->segments <= CHAT_SEGMENTS && req->bindings && req->bindings <= CHAT_BINDINGS
        && req->groups && req->groups <= CHAT_GROUPS
        && req->relocation_bytes && req->relocation_bytes <= CHAT_RELOC_BYTES
        && !(req->relocation_bytes % 16)
        && req->program_bytes && req->program_bytes <= CHAT_PROGRAM_BYTES
        && req->constant_bytes <= CHAT_CONSTANT_BYTES
        && req->work_bytes >= CACHE_BYTES && req->work_bytes <= WORK_BYTES;
}

static int receive_window(const struct chat_request *req)
{
    return read_all(segments, req->segments * sizeof(*segments)) == 1
        && read_all(bindings, req->bindings * sizeof(*bindings)) == 1
        && read_all(groups, req->groups * sizeof(*groups)) == 1
        && read_all(relocations, req->relocation_bytes) == 1
        && read_all(programs, req->program_bytes) == 1
        && read_all(weights + WEIGHT_BYTES, req->constant_bytes) == 1
        && read_all(input, req->rows * INPUT_PITCH) == 1;
}

static int valid_groups(const struct chat_request *req)
{
    const uint64_t bounds[SYMBOLS] = {
        [WEIGHTS] = (uint64_t)WEIGHT_BYTES + req->constant_bytes,
        [WORK] = req->work_bytes,
        [INPUT] = req->rows * INPUT_PITCH,
        [OUTPUT] = req->score ? sizeof(logits) : 0,
        [SHARED_BUS] = LEASE_BYTES,
        [EVENT] = GLOBAL_EVENTS,
    };
    for (unsigned i = 0; i < req->groups; ++i) {
        const struct patch_group *group = &groups[i];
        if (group->symbol >= SYMBOLS || group->reserved
                || group->max_addend >= bounds[group->symbol]
                || group->offset % 16 || group->offset > req->relocation_bytes
                || !group->count || group->count > (req->relocation_bytes - group->offset) / 16)
            return 0;
    }
    for (unsigned i = 0; i < req->segments; ++i) {
        if (segments[i].event_count > GLOBAL_EVENTS)
            return 0;
        for (unsigned core = 0; core < 4; ++core)
            if (segments[i].roles[core] >= req->bindings)
                return 0;
    }
    return 1;
}

int cfos_entry(const struct cfos_args *args)
{
    if (args->rank || args->active_harts != 1)
        return 5;
    uint64_t shared;
    int status = llama_start(&shared);
    if (status)
        return status;
    unsigned seq = 0, token = 0, committed = 0;
    const uint64_t values[SYMBOLS] = {
        [WEIGHTS] = (uintptr_t)weights, [WORK] = (uintptr_t)work, [INPUT] = (uintptr_t)input,
        [OUTPUT] = (uintptr_t)logits, [SHARED_BUS] = shared,
    };
    for (;;) {
        struct chat_request req;
        int received = read_all(&req, sizeof(req));
        if (received == 0)
            break;
        if (received < 0 || req.magic != CHAT_MAGIC || req.seq != ++seq) {
            status = 7;
            break;
        }
        struct chat_reply reply = { .seq = seq, .token = NONE, .committed = committed };
        if (req.op == CHAT_WINDOW) {
            if (!valid_sizes(&req) || !receive_window(&req)) {
                status = 7;
                break;
            }
            if (req.prefix != committed || req.rows > KV_TOKENS - committed || !valid_groups(&req)) {
                reply.status = 7;
            } else {
                const struct llama_assets assets = {
                    bindings, groups, relocations, programs, 0,
                    req.bindings, req.groups, req.relocation_bytes, req.program_bytes,
                    instances[0], sizeof(instances[0])
                };
                uint64_t start = llama_cycle();
                for (unsigned i = 0; i < req.segments && !status; ++i)
                    status = llama_segment(&assets, &segments[i], values, ++token);
                if (status == CFOS_EXIT_DIRTY)
                    return status;
                llama_fence();
                if (!status && req.score) {
                    reply.token = llama_greedy(logits);
                    if (reply.token == NONE)
                        status = 8;
                }
                if (llama_lease(0, 0))
                    return CFOS_EXIT_DIRTY;
                reply.cycles = llama_cycle() - start;
                reply.status = status;
                if (!status)
                    reply.committed = committed += req.rows;
            }
        } else if (req.op == CHAT_RESET) {
            reply.committed = committed = 0;
        } else if (req.op != CHAT_STOP) {
            reply.status = 7;
        }
        if (write_reply(&reply) < 0) {
            status = 7;
            break;
        }
        if (req.op == CHAT_STOP || status)
            break;
    }
    if (llama_lease(0, 0))
        return CFOS_EXIT_DIRTY;
    return status;
}
