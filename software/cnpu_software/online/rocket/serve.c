#include "cfos.h"
#include "experiment.h"
#include "membw.h"
#include "assets.h"
#include "serve_wire.h"
#include "serve_llama.h"
#include "serve_scheduler.h"
#include <stddef.h>
#include <string.h>

struct test_bw {
    uint32_t rate, restored, profile, restored_profile;
    struct membw_stats stats;
};
struct request_slot {
    _Alignas(64) volatile struct online_command command;
    _Alignas(64) volatile struct online_result result;
    _Alignas(64) uint8_t input[INPUT_BYTES];
    _Alignas(64) uint8_t output[OUTPUT_BYTES + sizeof(struct test_bw) + 264];
};
static struct request_slot slots[REQUEST_SLOTS];
_Alignas(64) static volatile struct serve_state state = {.masks = 0xa5, .split = SERVE_INHERIT};
_Alignas(64) static volatile uint32_t test_ack;
static int active[2] = {-1, -1};
static uint32_t orders[2], order;
static int exclusive_vision;
static const unsigned sizes[] = SERVE_INPUT_SIZES;

_Static_assert(offsetof(struct request_slot, result) == 64, "result offset");
_Static_assert(offsetof(struct request_slot, input) == 128, "input offset");
_Static_assert(sizeof(struct online_result) == 40, "result size");
_Static_assert(sizeof(struct test_bw) == 56, "test bandwidth layout");

static void fence(void)
{
    asm volatile("fence iorw, iorw" ::: "memory");
}

static void complete_request(unsigned slot, struct online_result result)
{
    slots[slot].result = result;
    fence();
    slots[slot].result.id = slots[slot].command.id;
    fence();
}

static int queued(unsigned i)
{
    return slots[i].command.id && slots[i].command.id != slots[i].result.id
        && active[0] != (int)i && active[1] != (int)i;
}

static int choose(void)
{
    struct serve_candidate requests[REQUEST_SLOTS] = {0};
    unsigned count = 0;
    for (unsigned i = 0; i < REQUEST_SLOTS; ++i) {
        if (!queued(i))
            continue;
        const volatile struct online_command *cmd = &slots[i].command;
        unsigned ready = cmd->ready == cmd->id;
        fence();
        unsigned cost = cmd->model == 0 ? 12 : 28;
        if (cmd->op == SERVE_CHAT) {
            unsigned budget = 0;
            if (ready && cmd->bytes >= 4 && cmd->bytes <= 260)
                memcpy(&budget, slots[i].input, sizeof(budget));
            cost = 250 * (cmd->bytes / 4 + (budget <= 64 ? budget : 64));
        }
        requests[i] = (struct serve_candidate){cmd->id, cmd->op, cmd->model, cost, ready};
        ++count;
    }
    state.queued = count;
    return serve_choose(requests, REQUEST_SLOTS, state.policy, active[0] >= 0 || active[1] >= 0);
}

static int dispatch_vision(unsigned slot, struct online_command cmd, struct online_result *result)
{
    if (cmd.model >= MODEL_COUNT || cmd.bytes != sizes[cmd.model]) {
        result->status = 1;
        return 1;
    }
    if (exclusive_vision)
        return 0;
    struct stream stream;
    unsigned pool = profiles[state.profile].shared_bytes;
    unsigned first = state.split == SERVE_INHERIT ? pool / 2 : state.split;
    if (state.dual) {
        int compatible = 0;
        for (unsigned i = 0; i < 2; ++i) {
            unsigned mask = (state.masks >> (4 * i)) & 15u;
            if (!experiment_placement(cmd.model, mask, i ? pool - first : first,
                                      i ? first : 0, i * (GLOBAL_EVENTS / 2), GLOBAL_EVENTS / 2, &stream))
                continue;
            compatible = 1;
            if (active[i] >= 0)
                continue;
            result->status = experiment_start(i, stream, slots[slot].input, cmd.bytes);
            if (result->status)
                return 1;
            active[i] = slot;
            state.active[i] = cmd.id;
            orders[i] = ++order;
            return 0;
        }
        if (compatible)
            return 0;
    }
    if (active[0] >= 0 || active[1] >= 0)
        return 0;
    stream = (struct stream){profiles[state.profile].configs[cmd.model], 15, 0, 0};
    result->status = experiment_start(0, stream, slots[slot].input, cmd.bytes);
    if (result->status)
        return 1;
    exclusive_vision = 1;
    active[0] = slot;
    state.active[0] = cmd.id;
    orders[0] = ++order;
    return 0;
}

static unsigned inherit(unsigned old, unsigned value)
{
    return value == SERVE_INHERIT ? old : value;
}

static int valid_split(unsigned profile, unsigned split)
{
    unsigned pool = profiles[profile].shared_bytes;
    return split == SERVE_INHERIT || (split <= pool && split % (pool < (1u << 20) ? pool / 2 : pool / 4) == 0);
}

static int configure(struct membw device, struct online_command cmd)
{
    uint32_t profile = inherit(state.profile, cmd.profile), rate = inherit(state.rate, cmd.rate);
    uint32_t policy = inherit(state.policy, cmd.policy), dual = inherit(state.dual, cmd.dual);
    uint32_t masks = inherit(state.masks, cmd.masks), split = inherit(state.split, cmd.split);
    if (cmd.split == SERVE_INHERIT - 1)
        split = SERVE_INHERIT;
    if (profile >= PROFILE_COUNT || (SERVE_HAS_LLAMA && profile) || policy > 1 || dual > 1
            || masks > 255 || !(masks & 15) || !(masks >> 4) || (masks & (masks >> 4) & 15)
            || !valid_split(profile, split) || (cmd.rate != SERVE_INHERIT && (!device.base || rate > device.max)))
        return 9;
    if (cmd.rate != SERVE_INHERIT && !membw_set(device, rate))
        return membw_set(device, state.rate) ? 9 : CFOS_EXIT_DIRTY;
    int error = experiment_select(profile);
    if (error)
        return CFOS_EXIT_DIRTY;
    state.profile = profile;
    state.rate = membw_rate(device);
    state.policy = policy;
    state.dual = dual;
    state.masks = masks;
    state.split = split;
    ++state.version;
    return 0;
}

static int run_test(const struct cfos_args *args, struct membw device, const struct report *startup,
                    unsigned slot, struct online_command cmd, struct online_result *result)
{
    unsigned profile = inherit(state.profile, cmd.profile), rate = inherit(state.rate, cmd.rate);
    if (profile >= PROFILE_COUNT || (cmd.rate != SERVE_INHERIT && (!device.base || rate > device.max)))
        return 9;
    state.test = cmd.id;
    state.pause = cmd.id;
    fence();
    while (test_ack != cmd.id)
        fence();
    int error = 9;
    struct test_bw measurement = {.profile = profile, .restored_profile = state.profile};
    if (membw_set(device, rate)) {
        if (experiment_select(profile))
            return CFOS_EXIT_DIRTY;
        struct cfos_args io = *args;
        io.input = profiles[profile].test_input;
        io.output = slots[slot].output + sizeof(measurement);
        struct report *report = io.output;
        *report = *startup;
        report->magic = REPORT_MAGIC;
        report->run_id = args->run_id;
        report->failed_case = NONE;
        measurement.rate = membw_rate(device);
        error = experiment_run(&io);
        if (error == CFOS_EXIT_DIRTY)
            return error;
        measurement.stats = membw_finish(device);
        if (experiment_select(state.profile))
            return CFOS_EXIT_DIRTY;
    }
    if (!membw_set(device, state.rate))
        return CFOS_EXIT_DIRTY;
    measurement.restored = membw_rate(device);
    if (!error) {
        memcpy(slots[slot].output, &measurement, sizeof(measurement));
        result->bytes = sizeof(measurement) + profiles[profile].output_bytes;
    }
    state.test = state.pause = 0;
    fence();
    return cfos_write(&cmd.id, sizeof(cmd.id)) == sizeof(cmd.id) ? error : CFOS_EXIT_DIRTY;
}

int cfos_entry(const struct cfos_args *args)
{
    if (args->rank || args->active_harts != 1)
        return 1;
    struct report startup = {0};
    int error = experiment_init(args, &startup);
    if (error)
        return error;
    for (unsigned i = 1; i < PROFILE_COUNT; ++i)
        if ((error = experiment_select(i)) || (error = experiment_prepare(&startup)))
            return error;
    if ((error = experiment_select(0)))
        return error;
    struct membw device = membw_discover(args->dtb);
    state.rate = membw_rate(device);
    struct {
        uint64_t slots, state, ack;
        uint32_t stride, output, max_rate, max_output;
    } mail = {(uintptr_t)slots, (uintptr_t)&state, (uintptr_t)&test_ack, sizeof(slots[0]),
              offsetof(struct request_slot, output), device.base ? device.max : SERVE_INHERIT,
              sizeof(slots[0].output)};
    struct serve_message hello = {.magic = SERVE_MAGIC, .bytes = sizeof(mail)};
    if (cfos_write(&hello, sizeof(hello)) != sizeof(hello) || cfos_write(&mail, sizeof(mail)) != sizeof(mail))
        return 1;
    for (;;) {
        for (unsigned i = 0; i < 2; ++i) {
            if (active[i] < 0)
                continue;
            struct online_result result = {.context = i, .order = orders[i]};
            int step = experiment_step(i, slots[active[i]].output, &result);
            if (step == CFOS_EXIT_DIRTY)
                return step;
            if (step) {
                complete_request(active[i], result);
                if (!i)
                    exclusive_vision = 0;
                active[i] = -1;
                state.active[i] = 0;
            }
        }
        int slot = choose();
        if (slot < 0 || slots[slot].command.ready != slots[slot].command.id)
            continue;
        fence();
        struct online_command cmd = slots[slot].command;
        struct online_result result = {.context = SERVE_INHERIT};
        if (cmd.op == SERVE_INFER) {
            if (!dispatch_vision(slot, cmd, &result))
                continue;
        } else {
            if (active[0] >= 0 || active[1] >= 0)
                continue;
            switch (cmd.op) {
            case SERVE_SET:
                result.status = configure(device, cmd);
                if (!result.status) {
                    struct serve_state snapshot = state;
                    memcpy(slots[slot].output, &snapshot, sizeof(snapshot));
                    result.bytes = sizeof(snapshot);
                }
                break;
            case SERVE_TEST:
                result.status = run_test(args, device, &startup, slot, cmd, &result);
                break;
#if SERVE_HAS_LLAMA
            case SERVE_CHAT:
                state.active[0] = cmd.id;
                result.status = cmd.bytes % 4 || cmd.bytes > INPUT_BYTES ? 10 :
                    serve_llama_turn(cmd.model, (const void *)slots[slot].input, cmd.bytes / 4,
                                     (void *)slots[slot].output, &result.bytes);
                state.active[0] = 0;
                break;
            case SERVE_RESET:
                result.status = serve_llama_rewind(cmd.model, 0);
                break;
#endif
            case SERVE_STOP:
                complete_request(slot, result);
                return 0;
            default:
                result.status = 1;
            }
        }
        if (result.status == (uint32_t)CFOS_EXIT_DIRTY)
            return CFOS_EXIT_DIRTY;
        result.order = ++order;
        complete_request(slot, result);
    }
}
