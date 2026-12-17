#include "cfos.h"
#include "mailbox.h"
#include "experiment.h"
#include "membw.h"
#include "membw_bench.h"
#include "assets.h"
#include "serve_wire.h"
#include "serve_llama.h"
#include "serve_scheduler.h"
#include "serve_registry.h"
#include <stddef.h>
#include <string.h>

struct test_bw {
    uint32_t rate, restored, profile, restored_profile;
    struct membw_stats stats;
};
/* Keep room for the largest chat reply even with small vision/test assets. */
#define CHAT_OUTPUT_BYTES ((1024 + 2) * sizeof(uint32_t) + 5 * sizeof(uint64_t))
#define VISION_OUTPUT_BYTES (sizeof(struct test_bw) + sizeof(struct report) + MAX_TEST_CASES * (sizeof(struct scenario_report) + sizeof(struct membw_stats) + 2 * LOGITS_STRIDE + 128))
#define TEST_INPUT_BYTES (2 * INPUT_BYTES + MAX_TEST_CASES * sizeof(struct scenario) + 192)
struct request_slot {
    _Alignas(64) volatile struct online_command command;
    _Alignas(64) volatile struct online_result result;
    _Alignas(64) uint8_t input[TEST_INPUT_BYTES];
    _Alignas(64) uint8_t output[VISION_OUTPUT_BYTES > CHAT_OUTPUT_BYTES ? VISION_OUTPUT_BYTES : CHAT_OUTPUT_BYTES];
};
static struct request_slot slots[REQUEST_SLOTS];
_Alignas(64) static volatile struct serve_state state = {.masks = 0xa5, .split = SERVE_INHERIT};
_Alignas(64) static volatile uint32_t test_ack;
/* Dedicated application word in the gap between the CFOS console and stacks. */
_Static_assert(TEST_CANCEL_OFFSET >= CFOS_CONSOLE_OFFSET + sizeof(struct console)
               && TEST_CANCEL_OFFSET + sizeof(uint32_t) <= CFOS_STACK_BASE - CFOS_MAILBOX_ADDR,
               "test cancellation overlaps CFOS resident state");
static volatile uint32_t *const test_cancel = (void *)(CFOS_MAILBOX_ADDR + TEST_CANCEL_OFFSET);

int serve_test_cancelled(void)
{
    return *test_cancel == state.test;
}

static int active[2] = {-1, -1};
static uint32_t orders[2], order;
static int exclusive_vision;
static struct vision_progress progress[REQUEST_SLOTS];
static uint32_t vision_order[REQUEST_SLOTS];
static int chat_slot = -1;
static uint32_t chat_order;
static unsigned chat_bypasses;
static unsigned chat_yields;
static unsigned chat_boundary, chat_last_yield;
static unsigned priority_yields[REQUEST_SLOTS];
static unsigned transitions[REQUEST_SLOTS];
static struct schedule_time {
    uint64_t ready, dispatched, paused, pause_started;
} schedule_times[REQUEST_SLOTS];



_Static_assert(offsetof(struct request_slot, result) == 64, "result offset");
_Static_assert(offsetof(struct request_slot, input) == 128, "input offset");
_Static_assert(sizeof(struct online_result) == 64, "result size");
_Static_assert(sizeof(struct test_bw) == 56, "test bandwidth layout");

static void fence(void)
{
    asm volatile("fence iorw, iorw" ::: "memory");
}

static uint64_t cycle(void)
{
    uint64_t now;
    asm volatile("rdcycle %0" : "=r"(now) :: "memory");
    return now;
}

static void complete_request(unsigned slot, struct online_result result)
{
    result.ready = schedule_times[slot].ready;
    result.dispatched = schedule_times[slot].dispatched;
    result.paused = schedule_times[slot].paused;
    if (!result.done)
        result.done = cycle();
    schedule_times[slot] = (struct schedule_time){0};
    progress[slot] = (struct vision_progress){0};
    vision_order[slot] = 0;
    priority_yields[slot] = 0;
    transitions[slot] = 0;
    slots[slot].result = result;
    fence();
    slots[slot].result.id = slots[slot].command.id;
    fence();
}

static void dispatch_started(unsigned slot)
{
    uint64_t now = cycle();
    if (!schedule_times[slot].ready)
        schedule_times[slot].ready = now;
    if (!schedule_times[slot].dispatched)
        schedule_times[slot].dispatched = now;
    if (schedule_times[slot].pause_started) {
        schedule_times[slot].paused += now - schedule_times[slot].pause_started;
        schedule_times[slot].pause_started = 0;
    }
}

static int queued(unsigned i)
{
    /* A paused vision request still owns its mailbox and HBM workspace. */
    return slots[i].command.id && slots[i].command.id != slots[i].result.id
        && active[0] != (int)i && active[1] != (int)i && chat_slot != (int)i;
}

static int first_control(void)
{
    int selected = -1;
    for (unsigned i = 0; i < REQUEST_SLOTS; ++i) {
        const volatile struct online_command *cmd = &slots[i].command;
        if (queued(i) && cmd->op != SERVE_INFER && cmd->op != SERVE_CHAT
                && (selected < 0 || cmd->id < slots[selected].command.id))
            selected = i;
    }
    return selected;
}

static unsigned request_cost(unsigned i)
{
    const volatile struct online_command *cmd = &slots[i].command;
    if (cmd->op == SERVE_CHAT) {
        unsigned budget = 0;
        if (cmd->ready == cmd->id && cmd->bytes >= 4 && cmd->bytes <= INPUT_BYTES) {
            fence();
            memcpy(&budget, slots[i].input, sizeof(budget));
        }
        return registry.llama.cost * (cmd->bytes / 4 + (budget < 1024 ? budget : 1024));
    }
    return cmd->model < registry.vision_count ? registry.entries[cmd->model].cost : 0;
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
        unsigned cost = state.granularity && priority_yields[i] >= 2 ? 0 : request_cost(i);
        if (cmd->op == SERVE_CHAT && chat_slot >= 0)
            ready = 0;
        requests[i] = (struct serve_candidate){cmd->id, cmd->op, cmd->model, cost, ready};
        ++count;
    }
    state.queued = count;
    return serve_choose(requests, REQUEST_SLOTS, state.policy != 0,
                        chat_slot >= 0 || active[0] >= 0 || active[1] >= 0);
}

static int dispatch_vision(unsigned slot, struct online_command cmd, struct online_result *result)
{
    if (!registry_vision(cmd.model, state.profile) || cmd.bytes != registry.entries[cmd.model].input_bytes) {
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
            dispatch_started(slot);
            result->status = experiment_start(i, stream, slots[slot].input, slot, &progress[slot]);
            if (result->status)
                return 1;
            active[i] = slot;
            state.active[i] = cmd.id;
            if (!vision_order[slot])
                vision_order[slot] = ++order;
            orders[i] = vision_order[slot];
            return 0;
        }
        if (compatible)
            return 0;
    }
    if (active[0] >= 0 || active[1] >= 0)
        return 0;
    stream = (struct stream){profiles[state.profile].configs[cmd.model], 15, 0, 0};
    dispatch_started(slot);
    result->status = experiment_start(0, stream, slots[slot].input, slot, &progress[slot]);
    if (result->status)
        return 1;
    exclusive_vision = 1;
    active[0] = slot;
    state.active[0] = cmd.id;
    if (!vision_order[slot])
        vision_order[slot] = ++order;
    orders[0] = vision_order[slot];
    return 0;
}

static int can_share(unsigned slot, unsigned masks, unsigned split)
{
    unsigned pool = profiles[state.profile].shared_bytes;
    unsigned first = split == SERVE_INHERIT ? pool / 2 : split;
    struct stream stream;
    for (unsigned i = 0; i < 2; ++i)
        if (experiment_placement(slots[slot].command.model, (masks >> (4 * i)) & 15u,
                                 i ? pool - first : first, i ? first : 0,
                                 i * (GLOBAL_EVENTS / 2), GLOBAL_EVENTS / 2, &stream))
            return 1;
    return 0;
}

static int can_dispatch_vision(unsigned slot, unsigned context)
{
    unsigned pool = profiles[state.profile].shared_bytes;
    unsigned first = state.split == SERVE_INHERIT ? pool / 2 : state.split;
    unsigned mask = (state.masks >> (4 * context)) & 15u;
    struct stream stream;
    return experiment_placement(slots[slot].command.model, mask, context ? pool - first : first,
                                context ? first : 0, context * (GLOBAL_EVENTS / 2), GLOBAL_EVENTS / 2, &stream);
}

static unsigned inherit(unsigned old, unsigned value)
{
    return value == SERVE_INHERIT ? old : value;
}

static int valid_split(unsigned profile, unsigned split)
{
    unsigned pool = profiles[profile].shared_bytes;
    if (!pool)
        return split == SERVE_INHERIT || split == 0;
    return split == SERVE_INHERIT || (split <= pool && split % (pool < (1u << 20) ? pool / 2 : pool / 4) == 0);
}

static int configure(struct membw device, struct online_command cmd)
{
    uint32_t profile = inherit(state.profile, cmd.profile), rate = inherit(state.rate, cmd.rate);
    uint32_t policy = inherit(state.policy, cmd.policy), dual = inherit(state.dual, cmd.dual);
    uint32_t masks = inherit(state.masks, cmd.masks), split = inherit(state.split, cmd.split);
    uint32_t granularity = inherit(state.granularity, cmd.granularity);
    if (cmd.policy != SERVE_INHERIT && cmd.granularity == SERVE_INHERIT)
        granularity = policy == 2 ? 1 : 0;
    if (cmd.split == SERVE_INHERIT - 1)
        split = SERVE_INHERIT;
    if (profile >= registry.profile_count || policy > 2 || dual > 1
            || (granularity != 0 && granularity != 1 && granularity != 4) || (!policy && granularity)
            || masks > 255 || !(masks & 15) || !(masks >> 4) || (masks & (masks >> 4) & 15)
            || !valid_split(profile, split) || (cmd.rate != SERVE_INHERIT && (!device.base || rate > device.max)))
        return 9;
    if (registry_missing(profile))
        return 0x20000 | registry_missing(profile);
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
    state.granularity = granularity;
    ++state.version;
    return 0;
}

static int rebalance(struct online_command cmd)
{
    unsigned masks = inherit(state.masks, cmd.masks), split = inherit(state.split, cmd.split);
    if (cmd.split == SERVE_INHERIT - 1)
        split = SERVE_INHERIT;
    if (!state.dual || masks > 255 || !(masks & 15) || !(masks >> 4)
            || (masks & (masks >> 4) & 15) || !valid_split(state.profile, split))
        return 9;
    /* No previous lease is retained when this function is called. Validate
       resumption before publishing the split used by subsequent commits. */
    for (unsigned i = 0; i < REQUEST_SLOTS; ++i)
        if (queued(i) && progress[i].next && !can_share(i, masks, split))
            return 9;
    state.masks = masks;
    state.split = split;
    ++state.version;
    return 0;
}

static int run_bandwidth(const struct cfos_args *args, struct membw device,
                         const uint32_t *plan, unsigned bytes, uint8_t *output, unsigned *written)
{
    if (!device.base || bytes < 8 || bytes % 4 || bytes > 33 * 4)
        return 9;
    unsigned count = bytes / 4 - 1, bench_bytes = membw_bench_report_bytes();
    unsigned stride = sizeof(struct membw_stats) + bench_bytes + 8;
    if (count * stride > VISION_OUTPUT_BYTES - sizeof(struct test_bw))
        return 9;
    for (unsigned i = 0; i < count; ++i)
        if (plan[i + 1] > device.max)
            return 9;
    for (unsigned i = 0; i < count; ++i) {
        if (serve_test_cancelled())
            return SERVE_CANCELLED;
        uint32_t rate = plan[i + 1], cap[2] = {rate, 0};
        _Alignas(64) uint8_t report[2048];
        unsigned size = membw_bench_prepare(plan[0]);
        if (!size || !membw_set(device, rate))
            return 9;
        int error = membw_bench(args, size, report, sizeof(report));
        struct membw_stats stats = membw_finish(device);
        if (error)
            return error;
        memcpy(output, cap, sizeof(cap));
        memcpy(output + sizeof(cap), &stats, sizeof(stats));
        memcpy(output + sizeof(cap) + sizeof(stats), report, bench_bytes);
        output += stride;
    }
    *written = count * stride;
    return 0;
}

static int run_test(const struct cfos_args *args, struct membw device, const struct report *startup,
                    unsigned slot, struct online_command cmd, struct online_result *result)
{
    unsigned profile = inherit(state.profile, cmd.profile), rate = inherit(state.rate, cmd.rate);
    if (profile >= registry.profile_count || (cmd.rate != SERVE_INHERIT && (!device.base || rate > device.max)))
        return 9;
    if (cmd.bytes > TEST_INPUT_BYTES)
        return 9;
    if (!cmd.bytes)
        return 9;
    state.test_profile = profile;
    state.test_rate = rate;
    state.test = cmd.id;
    state.pause = cmd.id;
    fence();
    while (test_ack != cmd.id)
        fence();
    int error = 9;
    unsigned written = 0;
    struct test_bw measurement = {.profile = profile, .restored_profile = state.profile};
    if (serve_test_cancelled())
        error = SERVE_CANCELLED;
    else if (!cmd.model || membw_set(device, rate)) {
        if (experiment_select(profile))
            return CFOS_EXIT_DIRTY;
        struct cfos_args io = *args;
        io.input = slots[slot].input;
        io.input_size = cmd.bytes;
        io.output = slots[slot].output + sizeof(measurement);
        struct report *report = io.output;
        *report = *startup;
        report->magic = REPORT_MAGIC;
        report->run_id = args->run_id;
        report->failed_case = NONE;
        measurement.rate = cmd.model ? membw_rate(device) : rate;
        if (cmd.model == 1)
            error = run_bandwidth(args, device, io.input, cmd.bytes, io.output, &written);
        else if (cmd.model == 2 && (registry.llama.profiles & (1u << profile)) && !(cmd.bytes % 4))
            error = serve_llama_test(io.input, cmd.bytes / 4, io.output,
                                     sizeof(slots[slot].output) - sizeof(measurement), &written);
        else if (!cmd.model)
            error = experiment_test(&io, sizeof(slots[slot].output) - sizeof(measurement), &written,
                                    device, rate, &measurement.stats);
        if (error == CFOS_EXIT_DIRTY)
            return error;
        if (cmd.model == 2)
            measurement.stats = membw_finish(device);
        if (experiment_select(state.profile))
            return CFOS_EXIT_DIRTY;
    }
    if (!membw_set(device, state.rate))
        return CFOS_EXIT_DIRTY;
    measurement.restored = membw_rate(device);
    if (!error && serve_test_cancelled())
        error = SERVE_CANCELLED;
    memcpy(slots[slot].output, &measurement, sizeof(measurement));
    result->bytes = sizeof(measurement);
    if (!error)
        result->bytes += written;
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
    if (registry_boot(args) || experiment_select(0))
        return 1;
    struct membw device = membw_discover(args->dtb);
    state.rate = membw_rate(device);
    *test_cancel = 0;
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
        for (unsigned i = 0; i < REQUEST_SLOTS; ++i) {
            if (!queued(i) || vision_order[i])
                continue;
            if (!schedule_times[i].ready && slots[i].command.ready == slots[i].command.id)
                schedule_times[i].ready = cycle();
            unsigned terminal = slots[i].command.terminal;
            if (terminal >= SERVE_CANCELLED && terminal <= SERVE_INPUT_FAILED)
                complete_request(i, (struct online_result){.context = SERVE_INHERIT,
                                                          .status = terminal, .order = ++order});
        }
        int control = first_control();
        int resize = control >= 0 && chat_slot < 0 && slots[control].command.op == SERVE_REBALANCE
            && slots[control].command.granularity == 1
            && slots[control].command.ready == slots[control].command.id;
        if (resize && !state.dual) {
            complete_request(control, (struct online_result){.context = SERVE_INHERIT, .status = 9, .order = ++order});
            continue;
        }
        int candidate = state.granularity ? choose() : -1;
        int ready_vision = candidate >= 0 && slots[candidate].command.op == SERVE_INFER
            && slots[candidate].command.ready == slots[candidate].command.id && chat_bypasses < 2;
        for (unsigned i = 0; i < 2; ++i) {
            if (active[i] < 0)
                continue;
            struct online_result result = {.context = i, .order = orders[i],
                                           .transitions = transitions[active[i]] | progress[active[i]].lease_masks << 16};
            unsigned running = active[i];
            int peer_can_run = ready_vision && state.dual && !exclusive_vision && active[1 - i] < 0
                && can_dispatch_vision(candidate, 1 - i);
            int yield = serve_should_yield(state.granularity, resize, ready_vision, peer_can_run,
                                          priority_yields[running],
                                          ready_vision ? request_cost(candidate) : 0, request_cost(running));
            int step = experiment_step(i, slots[active[i]].output, &result,
                                       resize ? 1 : yield ? state.granularity : 0);
            if (step == CFOS_EXIT_DIRTY)
                return step;
            if (step) {
                if (step == 1) {
                    complete_request(active[i], result);
                    if (chat_slot >= 0)
                        ++chat_bypasses;
                } else {
                    schedule_times[running].pause_started = cycle();
                    ++transitions[running];
                    if (!resize)
                        ++priority_yields[running];
                }
                if (!i)
                    exclusive_vision = 0;
                active[i] = -1;
                state.active[i] = 0;
            }
        }
        if (resize) {
            if (active[0] >= 0 || active[1] >= 0)
                continue;
            fence();
            struct online_result result = {.context = SERVE_INHERIT, .order = ++order};
            dispatch_started(control);
            result.status = rebalance(slots[control].command);
            if (!result.status) {
                struct serve_state snapshot = state;
                memcpy(slots[control].output, &snapshot, sizeof(snapshot));
                result.bytes = sizeof(snapshot);
            }
            complete_request(control, result);
            continue;
        }
        int slot = choose();
        int insert_vision = chat_slot >= 0 && chat_boundary != SERVE_INHERIT && state.granularity
            && (state.granularity == 1 || !chat_boundary)
            && chat_bypasses < 2 && slot >= 0 && slots[slot].command.op == SERVE_INFER
            && slots[slot].command.ready == slots[slot].command.id
            && request_cost(slot) < request_cost(chat_slot);
        if (chat_slot >= 0 && active[0] < 0 && active[1] < 0
                && !insert_vision) {
            struct online_result result = {.context = SERVE_INHERIT, .order = chat_order,
                                           .transitions = chat_yields | chat_last_yield << 16};
            state.active[0] = slots[chat_slot].command.id;
            dispatch_started(chat_slot);
            result.status = serve_llama_step((void *)slots[chat_slot].output, &result.bytes, &chat_boundary);
            chat_bypasses = 0;
            if (result.status == (uint32_t)CFOS_EXIT_DIRTY)
                return CFOS_EXIT_DIRTY;
            if (result.status || result.bytes) {
                complete_request(chat_slot, result);
                chat_slot = -1;
            }
            state.active[0] = 0;
            continue;
        }
        if (chat_slot >= 0 && !insert_vision)
            continue;
        if (slot < 0 || slots[slot].command.ready != slots[slot].command.id)
            continue;
        fence();
        struct online_command cmd = slots[slot].command;
        struct online_result result = {.context = SERVE_INHERIT};
        if (cmd.op == SERVE_INFER) {
            if (!dispatch_vision(slot, cmd, &result)) {
                if (chat_slot >= 0 && (active[0] == slot || active[1] == slot)
                        && !schedule_times[chat_slot].pause_started) {
                    schedule_times[chat_slot].pause_started = cycle();
                    ++chat_yields;
                    chat_last_yield = chat_boundary;
                }
                continue;
            }
        } else {
            if (active[0] >= 0 || active[1] >= 0)
                continue;
            dispatch_started(slot);
            switch (cmd.op) {
            case SERVE_REBALANCE:
                result.status = cmd.granularity == 0 ? rebalance(cmd) : 9;
                if (!result.status) {
                    struct serve_state snapshot = state;
                    memcpy(slots[slot].output, &snapshot, sizeof(snapshot));
                    result.bytes = sizeof(snapshot);
                }
                break;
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
            case SERVE_CHAT:
                if (chat_slot >= 0)
                    continue;
                result.status = !(registry.llama.profiles & (1u << state.profile)) || cmd.bytes % 4 || cmd.bytes > INPUT_BYTES ? 10 :
                    serve_llama_start(cmd.model, (const void *)slots[slot].input, cmd.bytes / 4);
                if (!result.status) {
                    chat_slot = slot;
                    chat_order = ++order;
                    chat_bypasses = 0;
                    chat_yields = 0;
                    chat_boundary = SERVE_INHERIT;
                    chat_last_yield = 0;
                    continue;
                }
                break;
            case SERVE_RESET:
                result.status = registry.llama.profiles ? serve_llama_rewind(cmd.model, 0) : 10;
                break;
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
