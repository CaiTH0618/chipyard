#include "cfos.h"
#include "cnpu_mmio.h"
#include "experiment.h"
#include "assets.h"

#include <libfdt.h>

enum error { BAD_INPUT = 1, BAD_HARDWARE, BAD_PLAN, PATCH_FAILED, CONTEXT_REJECTED, CONTEXT_FAULT, CONTEXT_TIMEOUT };

#ifdef CNPU_SERVE
#include "membw.h"
#include "serve_registry.h"
#include "serve_wire.h"
static unsigned selected_profile;
_Alignas(64) static uint8_t online_images[10][MAX_IMAGE_BYTES];
_Alignas(64) static uint8_t second_work[WORK_BYTES];
#ifdef REQUEST_WORK_BYTES
_Alignas(64) static uint8_t request_work[REQUEST_SLOTS][REQUEST_WORK_BYTES];
#else
_Alignas(64) static uint8_t request_work[REQUEST_SLOTS][(WORK_BYTES + 63u) & ~63u];
#endif
void *memcpy(void *dst, const void *src, size_t bytes);
#define current_assets (profiles[selected_profile])
#define weights current_assets.weights
#define programs current_assets.programs
#define relocations current_assets.relocations
#define patch_groups current_assets.patch_groups
#define bindings current_assets.bindings
#define models current_assets.models
#define segments current_assets.segments
#define configurations current_assets.configurations
#define scenarios current_assets.scenarios
#define asset_binding_count current_assets.binding_count
#define asset_config_count current_assets.config_count
#define asset_segment_count current_assets.segment_count
#define asset_scenario_count current_assets.scenario_count
#define asset_relocation_bytes current_assets.relocation_bytes
#define asset_output_bytes current_assets.output_bytes
#define asset_private_bytes current_assets.private_bytes
#define asset_shared_bytes current_assets.shared_bytes
#else
extern const uint8_t weights[], relocations[];
extern uint8_t programs[];
extern const struct patch_group patch_groups[];
extern const struct binding bindings[];
extern const struct model models[];
extern const struct segment segments[];
extern const struct configuration configurations[];
extern const struct scenario scenarios[];
static struct patch_state states[BINDING_COUNT];
#define asset_binding_count BINDING_COUNT
#define asset_config_count CONFIG_COUNT
#define asset_segment_count SEGMENT_COUNT
#define asset_scenario_count SCENARIO_COUNT
#define asset_relocation_bytes RELOCATION_BYTES
#define asset_output_bytes OUTPUT_BYTES
#define asset_private_bytes PRIVATE_SPM_BYTES
#define asset_shared_bytes SHARED_POOL_BYTES
#endif
_Alignas(64) static uint8_t current_logits[2][LOGITS_STRIDE];

_Alignas(64) static uint8_t work[WORK_BYTES];
static uint32_t context_base, context_stride;
static uint32_t next_token;
static uintptr_t mmio;
static uint64_t shared_base;
static const uint64_t segment_timeout = UINT64_C(2000000000);
static const uint64_t cleanup_timeout = UINT64_C(50000000);

/* The freestanding CFOS SDK can lower aggregate initialization to memset. */
void *memset(void *dst, int fill, size_t bytes)
{
    volatile uint8_t *out = dst;
    for (size_t i = 0; i < bytes; ++i)
        out[i] = (uint8_t)fill;
    return dst;
}

#ifdef CNPU_TEST_MMIO
#include "test_mmio.h"
#else
static inline uint64_t cycle(void)
{
    uint64_t value;
    __asm__ volatile ("rdcycle %0" : "=r"(value));
    return value;
}

static void fence(void)
{
    __asm__ volatile ("fence iorw, iorw" ::: "memory");
}

static uint32_t read_reg(uintptr_t offset)
{
    return cnpu_mmio_read32(mmio + offset);
}

static void write_reg(uintptr_t offset, uint32_t value)
{
    cnpu_mmio_write32(mmio + offset, value);
}

#endif

static void config_image(uintptr_t offset, struct image image)
{
    uint64_t address = (uintptr_t)image.data;
    write_reg(offset, address);
    write_reg(offset + 4, address >> 32);
    write_reg(offset + 8, image.bytes);
}

static uintptr_t locate(const void *dtb)
{
    if (!dtb || fdt_check_header(dtb))
        return 0;
    int node = fdt_node_offset_by_compatible(dtb, -1, "cnpu-control");
    int parent = fdt_parent_offset(dtb, node);
    if (node < 0 || parent < 0)
        return 0;
    int ac = fdt_address_cells(dtb, parent), sc = fdt_size_cells(dtb, parent), length;
    const fdt32_t *reg = fdt_getprop(dtb, node, "reg", &length);
    if (!reg || ac < 1 || ac > 2 || sc < 1 || sc > 2 || length < (ac + sc) * 4)
        return 0;
    uint64_t base = 0, span = 0;
    for (int i = 0; i < ac; ++i)
        base = (base << 32) | fdt32_to_cpu(reg[i]);
    for (int i = 0; i < sc; ++i)
        span = (span << 32) | fdt32_to_cpu(reg[ac + i]);
    const uint64_t need = cnpu_core_offset(3) + CNPU_JOB_STATUS_OFFSET + 4;
    return (base & 3) || span < need || base > UINTPTR_MAX - need ? 0 : base;
}

static uintptr_t context(unsigned i)
{
    return context_base + i * context_stride;
}

static int matches_hardware(uintptr_t base)
{
    return base == TARGET_MMIO_BASE
        && read_reg(CNPU_CONTRACT_LO_OFFSET) == (uint32_t)TARGET_CONTRACT_TAG
        && read_reg(CNPU_CONTRACT_HI_OFFSET) == (uint32_t)(TARGET_CONTRACT_TAG >> 32);
}

static int lease(unsigned i, unsigned mask, unsigned offset, unsigned size,
                 unsigned event_base, unsigned events)
{
    uintptr_t ctx = context(i);
    write_reg(ctx + CNPU_CTX_LEASE_MASK(0), mask);
    write_reg(ctx + CNPU_CTX_SPM_OFFSET, offset);
    write_reg(ctx + CNPU_CTX_SPM_BYTES, size);
    write_reg(ctx + CNPU_CTX_EVENT_BASE, event_base);
    write_reg(ctx + CNPU_CTX_EVENT_COUNT, events);
    fence();
    write_reg(ctx + CNPU_CTX_COMMAND, CNPU_CTX_COMMIT_LEASE);
    fence();
    return !read_reg(ctx + CNPU_CTX_RESULT);
}

static int commit(unsigned i, const struct stream *stream)
{
    const struct configuration *config = stream ? &configurations[stream->config] : NULL;
    if (stream && (stream->lease_offset > asset_shared_bytes
                   || config->lease_bytes > asset_shared_bytes - stream->lease_offset))
        return 0;
    return lease(i, stream ? stream->mask : 0, stream ? stream->lease_offset : 0,
                 config ? config->lease_bytes : 0, stream ? stream->event_base : 0,
                 config ? config->event_count : 0);
}

struct flight {
    struct segment_timing timing;
    uint64_t submitted;
    uint32_t token;
    int active, timed, phase, switched, aborting;
};

static int launch(unsigned i, struct flight *job, const struct image core[4], struct image shared)
{
    uintptr_t ctx = context(i);
    uint64_t start = cycle();
    for (unsigned phys = 0; phys < 4; ++phys)
        if (core[phys].bytes)
            config_image(cnpu_core_offset(phys) + CNPU_JOB_BASE_LO_OFFSET, core[phys]);
    config_image(ctx + CNPU_CTX_DMA_BASE_LO, shared);
    write_reg(ctx + CNPU_CTX_RUN_MASK(0), job->timing.mask);
    job->token = ++next_token;
    write_reg(ctx + CNPU_CTX_TOKEN, job->token);
    fence();
    write_reg(ctx + CNPU_CTX_COMMAND, CNPU_JOB_START);
    fence();
    job->submitted = cycle();
    job->timing.submit_cycles = job->submitted - start;
    job->active = !read_reg(ctx + CNPU_CTX_RESULT);
    return job->active ? 0 : CONTEXT_REJECTED;
}

static int finish(unsigned i, struct flight *job, struct report *report, uint64_t done)
{
    uintptr_t ctx = context(i);
    uint32_t status = read_reg(ctx + CNPU_CTX_STATUS);
    if (read_reg(ctx + CNPU_CTX_ACTIVE_TOKEN) != job->token)
        return CFOS_EXIT_DIRTY;
    if (status == CNPU_JOB_FAULT && !report->error) {
        report->error = CONTEXT_FAULT;
        report->status = status;
        report->cause = read_reg(ctx + CNPU_CTX_FAULT_CAUSE);
        report->member = read_reg(ctx + CNPU_CTX_FAULT_MEMBER);
        report->subprogram = read_reg(ctx + CNPU_CTX_FAULT_SUBPROGRAM);
        report->pc = read_reg(ctx + CNPU_CTX_FAULT_PC);
    }
    fence();
    write_reg(ctx + CNPU_CTX_COMMAND, CNPU_JOB_ACK);
    fence();
    if (read_reg(ctx + CNPU_CTX_STATUS) != CNPU_JOB_IDLE)
        return CFOS_EXIT_DIRTY;
    job->timing.device_cycles = done - job->submitted;
    job->timing.ack_cycles = cycle() - done;
    job->active = 0;
    return status == CNPU_JOB_DONE ? 0 : CONTEXT_FAULT;
}

static int overlap(uint32_t a, uint32_t n, uint32_t b, uint32_t m)
{
    return n && m && a < b + m && b < a + n;
}

static int valid_phase(const struct stream streams[2])
{
    unsigned used = 0;
    uint32_t lease[2] = {0}, events[2] = {0};
    for (unsigned i = 0; i < 2; ++i) {
        const struct stream *stream = &streams[i];
        if (stream->config == NONE) {
            if (stream->mask || stream->lease_offset || stream->event_base)
                return 0;
            continue;
        }
        if (stream->config >= asset_config_count || !stream->mask || stream->mask >= 16
                || (stream->mask & used))
            return 0;
        used |= stream->mask;
        const struct configuration *config = &configurations[stream->config];
        unsigned cores = 0;
        for (unsigned mask = stream->mask; mask; mask &= mask - 1)
            ++cores;
        if (cores != config->core_count || !config->count
                || config->start > asset_segment_count || config->count > asset_segment_count - config->start
                || stream->lease_offset > asset_shared_bytes || (stream->lease_offset & 31)
                || config->lease_bytes > asset_shared_bytes - stream->lease_offset
                || stream->event_base > GLOBAL_EVENTS || config->event_count > GLOBAL_EVENTS - stream->event_base)
            return 0;
        lease[i] = config->lease_bytes;
        events[i] = config->event_count;
    }
    return used && !overlap(streams[0].lease_offset, lease[0], streams[1].lease_offset, lease[1])
        && !overlap(streams[0].event_base, events[0], streams[1].event_base, events[1]);
}

static int update(unsigned id, unsigned model, const uint64_t values[SYMBOLS], unsigned phases,
                  const struct configuration *config, struct image *image, unsigned second)
{
    if (id >= asset_binding_count || bindings[id].model != model)
        return -1;
    const struct binding *b = &bindings[id];
    if (b->private_end > asset_private_bytes)
        return -1;
    if (config && (b->shared_end > config->lease_bytes || b->event_need > config->event_count))
        return -1;
#ifdef CNPU_SERVE
    struct patch_state fresh = {0};
    struct patch_state *patch = &fresh;
    if (b->bytes > MAX_IMAGE_BYTES)
        return -1;
    *image = (struct image){online_images[second], b->bytes};
    memcpy(image->data, programs + b->offset, b->bytes);
    phases |= LOAD;
#else
    (void)second;
    *image = (struct image){programs + b->offset, b->bytes};
    struct patch_state *patch = &states[id];
#endif
    return patch_image(*image, patch_groups + b->group, b->groups, relocations,
                       asset_relocation_bytes, patch, values, phases);
}

static int prepare_bound(unsigned i, unsigned model, const struct stream *stream,
                         const struct cursor *cursor, uintptr_t input, uintptr_t arena, struct segment_timing *timing,
                   struct image core[4], struct image *shared)
{
    uint64_t start = cycle();
    const struct configuration *config = &configurations[stream->config];
    const struct segment *segment = &segments[config->start + cursor->seg];
    const uint64_t values[SYMBOLS] = {
#ifdef CNPU_SERVE
        [WEIGHTS] = (uintptr_t)weights + models[model].weight,
        [WORK] = arena ? arena : (uintptr_t)(i ? second_work : work) + models[model].work,
#endif
        [INPUT] = input,
        [OUTPUT] = (uintptr_t)current_logits[i],
        [SHARED_BUS] = shared_base + stream->lease_offset,
        [SHARED_LOCAL] = stream->lease_offset,
        [EVENT] = 0,
    };
#ifndef CNPU_SERVE
    (void)arena;
#endif
    unsigned role = 0;
    for (unsigned phys = 0; phys < 4 && role < config->core_count && segment->roles[role] != NONE; ++phys) {
        if (!(stream->mask & (1u << phys)))
            continue;
        int n = update(segment->roles[role++], model, values, REQUEST | DYNAMIC, config, &core[phys], i * 5 + phys);
        if (n < 0)
            return PATCH_FAILED;
        timing->patch_writes += n;
        timing->mask |= 1u << phys;
    }
    if (segment->shared != NONE) {
        int n = update(segment->shared, model, values, REQUEST | DYNAMIC, config, shared, i * 5 + 4);
        if (n < 0)
            return PATCH_FAILED;
        timing->patch_writes += n;
    }
    timing->bind_cycles += cycle() - start;
    return role ? 0 : BAD_PLAN;
}

static int reached(const struct stream streams[2], const struct stream_report counts[2], unsigned minimum)
{
    for (unsigned i = 0; i < 2; ++i)
        if (streams[i].config != NONE && counts[i].completed_iters < minimum)
            return 0;
    return 1;
}

static void accumulate(struct window_report *out, const struct segment_timing *timing)
{
    out->device_cycles += timing->device_cycles;
    out->bind_cycles += timing->bind_cycles;
    out->lease_cycles += timing->lease_cycles;
    out->submit_cycles += timing->submit_cycles;
    out->ack_cycles += timing->ack_cycles;
    out->patch_writes += timing->patch_writes;
    ++out->window_segments;
}

static int run_scenario(struct report *report, struct scenario_report *out, const struct scenario *scenario,
                        const struct cfos_args *args, const unsigned model_ids[2],
                        const uintptr_t inputs[2], unsigned output_bytes)
{
    const struct stream *streams = scenario->phase[0];
    if (!valid_phase(streams) || !scenario->min_iters || scenario->switch_after >= scenario->min_iters)
        return BAD_PLAN;
    if (scenario->switch_after && !valid_phase(scenario->phase[1]))
        return BAD_PLAN;
    for (unsigned i = 0; i < 2; ++i) {
        if (streams[i].config == NONE) {
            if (scenario->switch_after && scenario->phase[1][i].config != NONE)
                return BAD_PLAN;
            continue;
        }
        if (configurations[streams[i].config].model != model_ids[i])
            return BAD_PLAN;
        uint32_t offset = scenario->output[i];
        if (offset > output_bytes || models[model_ids[i]].logits_bytes > output_bytes - offset
                || models[model_ids[i]].logits_bytes > models[model_ids[i]].output_bytes || models[model_ids[i]].output_bytes > LOGITS_STRIDE)
            return BAD_PLAN;
        if (scenario->switch_after && (scenario->phase[1][i].config == NONE
                || configurations[scenario->phase[1][i].config].model != model_ids[i]
                || configurations[streams[i].config].count != configurations[scenario->phase[1][i].config].count))
            return BAD_PLAN;
    }

    struct cursor cursors[2] = {0};
    struct flight jobs[2] = {0};
    struct stream_report warm[2] = {0};
    int allocation[2] = {0, 0};
    int timed = !scenario->warmup_iters, switching = 0, request_switch = 0, stop = 0, error = 0;
    uint64_t window_start = timed ? cycle() : 0, phase_start = window_start;
    for (unsigned i = 0; i < 2; ++i) {
        cursors[i].whole_window = cursors[i].whole_phase = 1;
        if (streams[i].config != NONE && !commit(i, &streams[i]))
            error = CONTEXT_REJECTED;
    }
    while (1) {
        if (request_switch) {
            switching = 1;
            phase_start = cycle();
            out->phase[0].window_cycles = phase_start - window_start;
            request_switch = 0;
        }
        uint32_t terminal = read_reg(CNPU_CTX_TERMINAL_MASK_OFFSET);
        for (unsigned i = 0; i < 2; ++i) {
            struct flight *job = &jobs[i];
            if (!job->active || !(terminal & (1u << i)))
                continue;
            uint64_t done = cycle();
            int failed = finish(i, job, report, done);
            if (failed == CFOS_EXIT_DIRTY)
                return failed;
            if (failed) {
                if (!error)
                    error = failed;
                continue;
            }
            if (stop || error)
                continue;
            struct stream_report *whole = &out->window.stream[i];
            struct stream_report *part = &out->phase[job->phase].stream[i];
            struct cursor *cursor = &cursors[i];
            if (job->timed) {
                accumulate(&out->window, &job->timing);
                accumulate(&out->phase[job->phase], &job->timing);
                ++whole->completed_segs;
                ++part->completed_segs;
                if (job->switched) {
                    out->switch_bind_cycles += job->timing.bind_cycles;
                    out->switch_lease_cycles += job->timing.lease_cycles;
                    out->switch_submit_cycles += job->timing.submit_cycles;
                    out->switch_ack_cycles += job->timing.ack_cycles;
                    out->switch_patch_writes += job->timing.patch_writes;
                }
            }
            if (!advance(cursor, configurations[streams[i].config].count))
                continue;
            uint8_t *saved = (uint8_t *)args->output + scenario->output[i];
            uint64_t hash = UINT64_C(0xcbf29ce484222325);
            for (unsigned j = 0; j < models[model_ids[i]].logits_bytes; ++j) {
                uint8_t byte = ((volatile const uint8_t *)current_logits[i])[j];
                saved[j] = byte;
                hash = (hash ^ byte) * UINT64_C(0x100000001b3);
            }
            int mismatch = cursor->has_hash && hash != cursor->hash;
            cursor->hash = hash;
            cursor->has_hash = 1;
            whole->hash_mismatches += mismatch;
            if (!job->timed) {
                ++warm[i].completed_iters;
                if (timed)
                    cursor->whole_window = cursor->whole_phase = 1;
                continue;
            }
            part->hash_mismatches += mismatch;
            complete(whole, &cursor->whole_window, done - window_start);
            if (!switching || job->phase)
                complete(part, &cursor->whole_phase, done - (job->phase ? phase_start : window_start));
        }

#ifdef CNPU_SERVE
        if (!error && terminal && serve_test_cancelled())
            error = SERVE_CANCELLED;
#endif
        if (!timed && reached(streams, warm, scenario->warmup_iters)) {
            for (unsigned i = 0; i < 2; ++i)
                cursors[i].whole_window = cursors[i].whole_phase = !cursors[i].seg && !jobs[i].active;
            phase_start = window_start = cycle();
            timed = 1;
        }
        request_switch = timed && !switching && scenario->switch_after &&
            reached(streams, out->window.stream, scenario->switch_after);
        if (timed && !stop && reached(streams, out->window.stream, scenario->min_iters)
                && (!scenario->switch_after || (switching && reached(streams, out->phase[1].stream,
                    scenario->min_iters - scenario->switch_after)))) {
            uint64_t end = cycle();
            out->window.window_cycles = end - window_start;
            out->phase[switching].window_cycles = end - phase_start;
            out->switch_old_segments = out->phase[0].window_segments;
            stop = 1;
        }
        for (unsigned i = 0; i < 2; ++i) {
            struct flight *job = &jobs[i];
            if (!job->active)
                continue;
            uint64_t elapsed = cycle() - job->submitted;
            if (job->aborting && elapsed > cleanup_timeout)
                return CFOS_EXIT_DIRTY;
            if (!job->aborting && elapsed > segment_timeout) {
                if (!error)
                    error = CONTEXT_TIMEOUT;
                write_reg(context(i) + CNPU_CTX_COMMAND, CNPU_CTX_ABORT);
                fence();
                job->aborting = 1;
                job->submitted = cycle();
            }
        }
        if (stop || error) {
            if (!jobs[0].active && !jobs[1].active) {
                for (unsigned i = 0; i < 2; ++i)
                    if (streams[i].config != NONE && !commit(i, NULL))
                        return CFOS_EXIT_DIRTY;
                report->failed_phase = error ? (unsigned)(timed ? switching + 1 : 0) : 0;
                return error;
            }
            continue;
        }

        unsigned blocked = 0;
        for (unsigned i = 0; i < 2 && !error; ++i) {
            if (jobs[i].active || streams[i].config == NONE)
                continue;
            struct flight job = {.timed = timed, .phase = switching};
            const struct stream *next = &scenario->phase[switching][i];
            if (switching && allocation[i] != 1) {
                uint64_t begin = cycle();
                if (!commit(i, next)) {
                    blocked |= 1u << i;
                    continue;
                }
                job.timing.lease_cycles = cycle() - begin;
                allocation[i] = 1;
                job.switched = 1;
                cursors[i].whole_phase = !cursors[i].seg;
            }
            struct image core[4] = {0}, shared = {0};
            error = prepare_bound(i, model_ids[i], next, &cursors[i], inputs[i], 0,
                                  &job.timing, core, &shared);
            if (!error)
                error = launch(i, &job, core, shared);
            jobs[i] = job;
        }
        // A cyclic swap can temporarily park one idle context to break the ownership cycle.
        if (blocked == 3 && allocation[0] == 0 && allocation[1] == 0) {
            if (commit(0, NULL))
                allocation[0] = -1;
            else
                error = CONTEXT_REJECTED;
        } else if (blocked && !jobs[0].active && !jobs[1].active && blocked != 3) {
            error = CONTEXT_REJECTED;
        }
    }
}

#ifndef CNPU_SERVE
static
#endif
int experiment_prepare(struct report *report)
{
#ifdef CNPU_SERVE
    (void)report;
#else
    uint64_t start = cycle();
    for (unsigned id = 0; id < asset_binding_count; ++id) {
        unsigned model = bindings[id].model;
        const uint64_t values[SYMBOLS] = {
            [WEIGHTS] = (uintptr_t)weights + models[model].weight,
            [WORK] = (uintptr_t)work + models[model].work,
        };
        struct image image;
        int patched = update(id, model, values, LOAD, NULL, &image, 0);
        if (patched < 0)
            return report->error = PATCH_FAILED;
        report->load_writes += patched;
    }
    report->load_cycles = cycle() - start;
#endif
    return 0;
}

int experiment_init(const struct cfos_args *args, struct report *report)
{
    mmio = locate(args->dtb);
    if (!matches_hardware(mmio))
        return report->error = BAD_HARDWARE;
    if (read_reg(CNPU_CTX_COUNT_OFFSET) < 2)
        return report->error = BAD_HARDWARE;
    context_base = read_reg(CNPU_CTX_BASE_OFFSET);
    context_stride = read_reg(CNPU_CTX_STRIDE_OFFSET);
    if (context_base != cnpu_core_offset(4) || context_stride != CNPU_CTX_STRIDE)
        return report->error = BAD_HARDWARE;
    for (unsigned i = 0; i < 2; ++i)
        if (read_reg(context(i) + CNPU_CTX_STATUS) != CNPU_JOB_IDLE)
            return CFOS_EXIT_DIRTY;
    shared_base = (uint64_t)read_reg(CNPU_SHARED_SPM_BASE_HI_OFFSET) << 32 | read_reg(CNPU_SHARED_SPM_BASE_LO_OFFSET);
    if (shared_base != SHARED_BASE)
        return report->error = BAD_HARDWARE;

    return experiment_prepare(report);
}

#ifdef CNPU_SERVE
int experiment_test(const struct cfos_args *args, unsigned capacity, unsigned *written,
                    struct membw device, unsigned rate, struct membw_stats *total)
{
    const struct test_plan *plan = args->input;

    if (args->input_size < sizeof(*plan) || !plan->count || plan->count > MAX_TEST_CASES)
        return BAD_PLAN;
    unsigned input_start = sizeof(*plan) + plan->count * sizeof(struct scenario);
    unsigned stats_bytes = plan->count * sizeof(struct membw_stats);
    if (input_start > args->input_size || stats_bytes > capacity)
        return BAD_PLAN;
    capacity -= stats_bytes;
    uintptr_t inputs[2] = {0};
    for (unsigned i = 0; i < 2; ++i) {
        unsigned model = plan->model[i], offset = plan->input[i];
        if (model == NONE)
            continue;
        if (!registry_vision(model, selected_profile) || offset < input_start || (offset & 63)
                || offset > args->input_size || registry.entries[model].input_bytes > args->input_size - offset)
            return BAD_PLAN;
        inputs[i] = (uintptr_t)plan + offset;
    }
    const struct scenario *scenes = (const void *)(plan + 1);
    unsigned end = sizeof(struct report) + plan->count * sizeof(struct scenario_report);
    if (end > capacity)
        return BAD_PLAN;
    for (unsigned j = 0; j < plan->count; ++j) {
        if (!valid_phase(scenes[j].phase[0]) || scenes[j].switch_after
                || !scenes[j].min_iters || scenes[j].min_iters > 10000 || scenes[j].warmup_iters > 10000)
            return BAD_PLAN;
        for (unsigned i = 0; i < 2; ++i) {
            unsigned config = scenes[j].phase[0][i].config, offset = scenes[j].output[i];
            if (config == NONE)
                continue;
            unsigned model = plan->model[i];
            if (!inputs[i] || configurations[config].model != model
                    || offset < end || offset > capacity || models[model].logits_bytes > capacity - offset)
                return BAD_PLAN;
            end = offset + models[model].logits_bytes;
        }
    }
    struct report *report = args->output;
    struct scenario_report *cases = (void *)(report + 1);
    /* Keep the normal report and logits layout; append ordered HBM snapshots. */
    uint8_t *stats = (uint8_t *)args->output + end;
    uint64_t start = cycle();
    for (unsigned i = 0; i < plan->count; ++i) {
        if (serve_test_cancelled())
            return SERVE_CANCELLED;
        cases[i] = (struct scenario_report){0};
        if (!membw_set(device, rate))
            return BAD_PLAN;
        int error = run_scenario(report, &cases[i], &scenes[i], args, plan->model, inputs, capacity);
        if (error == CFOS_EXIT_DIRTY)
            return error;
        /* run_scenario drains the contexts before returning. FINISH clears the cap. */
        struct membw_stats scene = membw_finish(device);
        total->cycles += scene.cycles;
        total->read_bytes += scene.read_bytes;
        total->write_bytes += scene.write_bytes;
        total->read_limited_cycles += scene.read_limited_cycles;
        total->write_limited_cycles += scene.write_limited_cycles;
        if (error) {
            report->failed_case = i;
            report->error = error;
            return error;
        }
        memcpy(stats + i * sizeof(scene), &scene, sizeof(scene));
        ++report->done;
    }
    report->total_cycles = cycle() - start;
    *written = end + stats_bytes;
    return 0;
}

int experiment_select(unsigned profile)
{
    if (profile >= registry.profile_count)
        return BAD_PLAN;
    for (unsigned i = 0; i < 2; ++i)
        if (read_reg(context(i) + CNPU_CTX_STATUS) != CNPU_JOB_IDLE)
            return CFOS_EXIT_DIRTY;
    selected_profile = profile;
    return 0;
}

static struct online_job {
    struct flight flight;
    struct cursor cursor;
    struct stream stream;
    uintptr_t input;
    uintptr_t arena;
    struct vision_progress *progress;
    int occupied;
} online_jobs[2];

int experiment_placement(unsigned model, unsigned mask, unsigned bytes, unsigned offset,
                         unsigned event, unsigned event_budget, struct stream *stream)
{
    unsigned cores = 0;
    for (unsigned bits = mask; bits; bits &= bits - 1)
        ++cores;
    for (unsigned i = 0; i < asset_config_count; ++i) {
        const struct configuration *c = &configurations[i];
        if (c->model == model && c->core_count == cores && c->lease_bytes == bytes
                && c->event_count <= event_budget) {
            *stream = (struct stream){i, mask, bytes ? offset : 0, event};
            return 1;
        }
    }
    return 0;
}

int experiment_start(unsigned i, struct stream stream, const void *input, unsigned slot,
                     struct vision_progress *progress)
{
    struct online_job *job = &online_jobs[i], *peer = &online_jobs[1 - i];
    struct stream streams[2] = {{.config = NONE}, {.config = NONE}};
    streams[i] = stream;
    if (peer->occupied)
        streams[1 - i] = peer->stream;
    if (job->occupied || stream.config >= asset_config_count || !valid_phase(streams))
        return BAD_PLAN;
    if (slot >= REQUEST_SLOTS || progress->next >= configurations[stream.config].count)
        return BAD_INPUT;
    if (!commit(i, &stream))
        return CONTEXT_REJECTED;
    progress->lease_masks |= 1u << stream.mask;
    uint64_t lease = stream.mask | ((uint64_t)stream.lease_offset << 4)
        | ((uint64_t)configurations[stream.config].lease_bytes << 32);
    if (!progress->first_lease)
        progress->first_lease = lease;
    else if (lease != progress->last_lease)
        ++progress->lease_changes;
    progress->last_lease = lease;
    *job = (struct online_job){.stream = stream, .input = (uintptr_t)input, .occupied = 1,
                               .arena = (uintptr_t)request_work[slot], .progress = progress};
    job->cursor.seg = progress->next;
    return 0;
}

int experiment_step(unsigned i, uint8_t *output, struct online_result *result, unsigned yield_stride)
{
    struct online_job *job = &online_jobs[i];
    const struct configuration *config = &configurations[job->stream.config];
    struct flight *flight = &job->flight;
    int error = 0;
    if (flight->active) {
        if (read_reg(CNPU_CTX_TERMINAL_MASK_OFFSET) & (1u << i)) {
            struct report report = {0};
            error = finish(i, flight, &report, cycle());
            uint64_t elapsed = flight->timing.device_cycles;
            job->progress->device += elapsed;
            if (elapsed > job->progress->longest)
                job->progress->longest = elapsed;
            if (flight->aborting && error != CFOS_EXIT_DIRTY)
                error = CONTEXT_TIMEOUT;
            if (error || advance(&job->cursor, config->count))
                goto done;
            job->progress->next = job->cursor.seg;
            if (yield_stride && job->cursor.seg % yield_stride == 0) {
                if (!commit(i, NULL))
                    return CFOS_EXIT_DIRTY;
                job->occupied = 0;
                job->progress->last_yield = job->cursor.seg;
                return 2;
            }
        } else {
            uint64_t elapsed = cycle() - flight->submitted;
            if (flight->aborting && elapsed > cleanup_timeout)
                return CFOS_EXIT_DIRTY;
            if (!flight->aborting && elapsed > segment_timeout) {
                write_reg(context(i) + CNPU_CTX_COMMAND, CNPU_CTX_ABORT);
                fence();
                flight->aborting = 1;
                flight->submitted = cycle();
            }
            return 0;
        }
    }
    *flight = (struct flight){0};
    struct image core[4] = {0}, shared = {0};
    error = prepare_bound(i, config->model, &job->stream, &job->cursor, job->input, job->arena,
                          &flight->timing, core, &shared);
    job->progress->bind += flight->timing.bind_cycles;
    if (!error)
        error = launch(i, flight, core, shared);
    if (!error) {
        if (!job->progress->started)
            job->progress->started = flight->submitted;
        return 0;
    }

done:
    if (error == CFOS_EXIT_DIRTY || !commit(i, NULL))
        return CFOS_EXIT_DIRTY;
    job->occupied = 0;
    result->status = error;
    result->started = job->progress->started;
    result->done = cycle();
    result->bytes = error ? 0 : models[config->model].logits_bytes;
    if (result->bytes) {
        memcpy(output, current_logits[i], result->bytes);
        const uint64_t timing[] = {job->progress->bind, job->progress->device, job->progress->longest};
        memcpy(output + result->bytes, timing, sizeof(timing));
        result->bytes += sizeof(timing);
        const uint64_t scheduling[] = {job->progress->first_lease, job->progress->last_lease,
                                       job->progress->lease_changes, job->progress->last_yield};
        memcpy(output + result->bytes, scheduling, sizeof(scheduling));
        result->bytes += sizeof(scheduling);
    }
    return 1;
}
#endif

#ifdef CNPU_SERVE
unsigned experiment_private_limit(void)
{
    return asset_private_bytes;
}

int experiment_llama_segment(const struct image core[4], unsigned events, unsigned shared_bytes)
{
    if (!lease(0, 15, 0, shared_bytes, 0, events))
        return CONTEXT_REJECTED;
    struct flight job = {.timing.mask = 15};
    struct report report = {0};
    int error = launch(0, &job, core, (struct image){0});
    if (!error) {
        while (!(read_reg(CNPU_CTX_TERMINAL_MASK_OFFSET) & 1)) {
            uint64_t elapsed = cycle() - job.submitted;
            if (job.aborting && elapsed > cleanup_timeout)
                return CFOS_EXIT_DIRTY;
            if (!job.aborting && elapsed > segment_timeout) {
                write_reg(context(0) + CNPU_CTX_COMMAND, CNPU_CTX_ABORT);
                fence();
                job.aborting = 1;
                job.submitted = cycle();
            }
        }
        error = finish(0, &job, &report, cycle());
        if (!error && job.aborting)
            error = CONTEXT_TIMEOUT;
    }
    if (error == CFOS_EXIT_DIRTY || !lease(0, 0, 0, 0, 0, 0))
        return CFOS_EXIT_DIRTY;
    return error;
}
#endif
