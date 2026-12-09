#include "cfos.h"
#include "cnpu_mmio.h"
#include "experiment.h"
#include "assets.h"

#include <libfdt.h>

enum error { BAD_INPUT = 1, BAD_HARDWARE, BAD_PLAN, PATCH_FAILED, MERGE_FAILED, GROUP_FAULT, GROUP_TIMEOUT };

extern const uint8_t weights[], relocations[];
extern uint8_t programs[];
extern const struct patch_group patch_groups[];
extern const struct binding bindings[];
extern const struct model models[];
extern const struct segment segments[];
extern const struct configuration configurations[];
_Alignas(64) static uint8_t current_logits[2][LOGITS_STRIDE];
extern const struct scenario scenarios[];

_Alignas(64) static uint8_t work[WORK_BYTES];
_Alignas(64) static uint8_t shared_image[MERGE_BYTES];
static struct patch_state states[BINDING_COUNT];
static uintptr_t mmio;
static uint64_t shared_base;
static const uint64_t group_timeout = UINT64_C(2000000000);
static const uint64_t cleanup_timeout = UINT64_C(50000000);

/* The freestanding CFOS SDK can lower aggregate initialization to memset. */
void *memset(void *dst, int fill, size_t bytes)
{
    volatile uint8_t *out = dst;
    for (size_t i = 0; i < bytes; ++i)
        out[i] = (uint8_t)fill;
    return dst;
}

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

static uint32_t wait_status(uint32_t a, uint32_t b, uint64_t timeout)
{
    uint64_t begin = cycle();
    uint32_t status;
    do {
        status = read_reg(CNPU_GROUP_STATUS_OFFSET);
    } while (status != a && status != b && cycle() - begin < timeout);
    return status;
}

static int run_group(struct report *report, struct group_timing *timing,
                     const struct image core[4], struct image shared)
{
    uint64_t start = cycle();
    for (unsigned phys = 0; phys < 4; ++phys)
        if (core[phys].bytes)
            config_image(cnpu_core_offset(phys) + CNPU_JOB_BASE_LO_OFFSET, core[phys]);
    if (shared.bytes)
        config_image(CNPU_SHARED_JOB_BASE_LO_OFFSET, shared);
    write_reg(CNPU_GROUP_FLAGS_OFFSET, shared.bytes ? CNPU_GROUP_INCLUDE_SHARED : 0);
    write_reg(CNPU_GROUP_CORE_MASK_OFFSET(0), timing->mask);
    fence();
    uint64_t submitted = cycle();
    write_reg(CNPU_GROUP_COMMAND_OFFSET, CNPU_JOB_START);
    fence();
    uint32_t status = wait_status(CNPU_JOB_DONE, CNPU_JOB_FAULT, group_timeout);
    uint64_t finished = cycle();
    timing->submit_cycles = submitted - start;
    timing->device_cycles = finished - submitted;
    if (status != CNPU_JOB_DONE) {
        report->error = status == CNPU_JOB_FAULT ? GROUP_FAULT : GROUP_TIMEOUT;
        if (status == CNPU_JOB_BUSY) {
            write_reg(CNPU_GROUP_COMMAND_OFFSET, CNPU_GROUP_ABORT);
            fence();
            status = wait_status(CNPU_JOB_FAULT, CNPU_JOB_DONE, cleanup_timeout);
        }
        report->status = status;
        if (status == CNPU_JOB_FAULT) {
            report->cause = read_reg(CNPU_GROUP_FAULT_CAUSE_OFFSET);
            report->member = read_reg(CNPU_GROUP_FAULT_MEMBER_ID_OFFSET);
            report->subprogram = read_reg(CNPU_GROUP_FAULT_SUBPROGRAM_ID_OFFSET);
            report->pc = read_reg(CNPU_GROUP_FAULT_PC_OFFSET);
        }
    }
    if (status != CNPU_JOB_DONE && status != CNPU_JOB_FAULT)
        return CFOS_EXIT_DIRTY;
    fence();
    write_reg(CNPU_GROUP_COMMAND_OFFSET, CNPU_JOB_ACK);
    fence();
    if (wait_status(CNPU_JOB_IDLE, CNPU_JOB_IDLE, cleanup_timeout) != CNPU_JOB_IDLE)
        return CFOS_EXIT_DIRTY;
    timing->ack_cycles = cycle() - finished;
    return report->error;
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
        if (stream->config >= CONFIG_COUNT || !stream->mask || stream->mask >= 16
                || (stream->mask & used))
            return 0;
        used |= stream->mask;
        const struct configuration *config = &configurations[stream->config];
        unsigned cores = 0;
        for (unsigned mask = stream->mask; mask; mask &= mask - 1)
            ++cores;
        if (config->model != i || cores != config->core_count || !config->count
                || config->start > SEGMENT_COUNT || config->count > SEGMENT_COUNT - config->start
                || stream->lease_offset > SHARED_BYTES || (stream->lease_offset & 31)
                || config->lease_bytes > SHARED_BYTES - stream->lease_offset
                || stream->event_base > GLOBAL_EVENTS || config->event_count > GLOBAL_EVENTS - stream->event_base)
            return 0;
        lease[i] = config->lease_bytes;
        events[i] = config->event_count;
    }
    return used && !overlap(streams[0].lease_offset, lease[0], streams[1].lease_offset, lease[1])
        && !overlap(streams[0].event_base, events[0], streams[1].event_base, events[1]);
}

static int update(unsigned id, unsigned model, const uint64_t values[SYMBOLS], unsigned phases,
                  const struct configuration *config, struct image *image)
{
    if (id >= BINDING_COUNT || bindings[id].model != model)
        return -1;
    const struct binding *b = &bindings[id];
    if (config && (b->shared_end > config->lease_bytes || b->event_need > config->event_count))
        return -1;
    *image = (struct image){programs + b->offset, b->bytes};
    return patch_image(*image, patch_groups + b->group, b->groups, relocations,
                       RELOCATION_BYTES, &states[id], values, phases);
}

static int prepare(const struct stream streams[2], const struct cursor cursors[2],
                   const struct cfos_args *args, struct group_timing *timing,
                   struct image core[4], struct image *shared)
{
    struct image pieces[2];
    unsigned count = 0;
    uint64_t start = cycle();
    for (unsigned i = 0; i < 2; ++i) {
        const struct stream *stream = &streams[i];
        if (stream->config == NONE)
            continue;
        const struct configuration *config = &configurations[stream->config];
        const struct segment *segment = &segments[config->start + cursors[i].seg];
        const uint64_t values[SYMBOLS] = {
            [INPUT] = (uintptr_t)args->input + models[i].input,
            [OUTPUT] = (uintptr_t)current_logits[i],
            [SHARED_BUS] = shared_base + stream->lease_offset,
            [SHARED_LOCAL] = stream->lease_offset,
            [EVENT] = stream->event_base,
        };
        unsigned role = 0;
        for (unsigned phys = 0; phys < 4 && role < config->core_count && segment->roles[role] != NONE; ++phys) {
            if (!(stream->mask & (1u << phys)))
                continue;
            int n = update(segment->roles[role++], i, values, REQUEST | DYNAMIC, config, &core[phys]);
            if (n < 0)
                return PATCH_FAILED;
            timing->patch_writes += n;
            timing->mask |= 1u << phys;
        }
        if (!role)
            return BAD_PLAN;
        if (segment->shared != NONE) {
            int n = update(segment->shared, i, values, REQUEST | DYNAMIC, config, &pieces[count]);
            if (n < 0)
                return PATCH_FAILED;
            timing->patch_writes += n;
            ++count;
        }
    }
    uint64_t patched = cycle();
    timing->bind_cycles = patched - start;
    if (count == 1) {
        *shared = pieces[0];
    } else if (count == 2) {
        shared->data = shared_image;
        shared->bytes = merge_shared(shared_image, MERGE_BYTES, pieces, count);
        if (!shared->bytes)
            return MERGE_FAILED;
        timing->merge_cycles = cycle() - patched;
    }
    return timing->mask ? 0 : BAD_PLAN;
}

static int reached(const struct stream streams[2], const struct stream_report counts[2], unsigned minimum)
{
    for (unsigned i = 0; i < 2; ++i)
        if (streams[i].config != NONE && counts[i].completed_iters < minimum)
            return 0;
    return 1;
}

static void accumulate(struct window_report *out, const struct group_timing *timing)
{
    out->device_cycles += timing->device_cycles;
    out->bind_cycles += timing->bind_cycles;
    out->merge_cycles += timing->merge_cycles;
    out->submit_cycles += timing->submit_cycles;
    out->ack_cycles += timing->ack_cycles;
    out->patch_writes += timing->patch_writes;
    ++out->window_groups;
}

static int run_scenario(struct report *report, struct scenario_report *out, const struct scenario *scenario,
                        const struct cfos_args *args)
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
        uint32_t offset = scenario->output[i];
        if (offset > OUTPUT_BYTES || models[i].logits_bytes > OUTPUT_BYTES - offset
                || models[i].logits_bytes > models[i].output_bytes || models[i].output_bytes > LOGITS_STRIDE)
            return BAD_PLAN;
        if (scenario->switch_after && (scenario->phase[1][i].config == NONE
                || configurations[streams[i].config].count != configurations[scenario->phase[1][i].config].count))
            return BAD_PLAN;
    }

    struct cursor cursors[2] = {0};
    struct stream_report warm[2] = {0};
    unsigned phase = 0;
    int timed = !scenario->warmup_iters;
    for (unsigned i = 0; i < 2; ++i)
        cursors[i].whole_window = cursors[i].whole_phase = 1;
    uint64_t window_start = timed ? cycle() : 0, phase_start = window_start;
    for (;;) {
        int switching = timed && !phase && scenario->switch_after
            && reached(streams, out->window.stream, scenario->switch_after);
        if (switching) {
            phase = 1;
            streams = scenario->phase[phase];
            phase_start = cycle();
            out->phase[0].window_cycles = phase_start - window_start;
            out->switch_group = out->window.window_groups;
            for (unsigned i = 0; i < 2; ++i)
                cursors[i].whole_phase = !cursors[i].seg;
        }

        struct image core[4] = {0}, shared = {0};
        struct group_timing timing = {0};
        int error = prepare(streams, cursors, args, &timing, core, &shared);
        if (!error)
            error = run_group(report, &timing, core, shared);
        if (error) {
            report->failed_phase = timed ? phase + 1 : 0;
            return error;
        }
        uint64_t done = cycle();
        if (timed) {
            accumulate(&out->window, &timing);
            accumulate(&out->phase[phase], &timing);
        }
        if (switching) {
            out->switch_bind_cycles = timing.bind_cycles;
            out->switch_merge_cycles = timing.merge_cycles;
            out->switch_submit_cycles = timing.submit_cycles;
            out->switch_ack_cycles = timing.ack_cycles;
            out->switch_patch_writes = timing.patch_writes;
        }
        for (unsigned i = 0; i < 2; ++i) {
            if (streams[i].config == NONE)
                continue;
            struct stream_report *whole = &out->window.stream[i], *part = &out->phase[phase].stream[i];
            if (timed) {
                ++whole->completed_segs;
                ++part->completed_segs;
            }
            struct cursor *cursor = &cursors[i];
            if (!advance(cursor, configurations[streams[i].config].count))
                continue;
            uint8_t *saved = (uint8_t *)args->output + scenario->output[i];
            uint64_t hash = UINT64_C(0xcbf29ce484222325);
            for (unsigned j = 0; j < models[i].logits_bytes; ++j) {
                uint8_t byte = ((volatile const uint8_t *)current_logits[i])[j];
                saved[j] = byte;
                hash = (hash ^ byte) * UINT64_C(0x100000001b3);
            }
            int mismatch = cursor->has_hash && hash != cursor->hash;
            if (!cursor->has_hash) {
                cursor->has_hash = 1;
                cursor->hash = hash;
            }
            whole->hash_mismatches += mismatch;
            if (!timed) {
                ++warm[i].completed_iters;
                continue;
            }
            part->hash_mismatches += mismatch;
            complete(whole, &cursor->whole_window, done - window_start);
            complete(part, &cursor->whole_phase, done - phase_start);
        }
        if (!timed && reached(streams, warm, scenario->warmup_iters)) {
            for (unsigned i = 0; i < 2; ++i)
                cursors[i].whole_window = cursors[i].whole_phase = !cursors[i].seg;
            window_start = phase_start = cycle();
            timed = 1;
        } else if (timed && reached(streams, out->window.stream, scenario->min_iters)
                && (!scenario->switch_after || (phase && reached(streams, out->phase[1].stream,
                                              scenario->min_iters - scenario->switch_after)))) {
            uint64_t end = cycle();
            out->window.window_cycles = end - window_start;
            out->phase[phase].window_cycles = end - phase_start;
            return 0;
        }
    }
}

int cfos_entry(const struct cfos_args *args)
{
    if (args->rank || args->active_harts != 1 || !args->input || !args->output
            || args->input_size != INPUT_BYTES || args->output_size != OUTPUT_BYTES
            || ((uintptr_t)args->input | (uintptr_t)args->output) & 31)
        return BAD_INPUT;

    struct report *report = args->output;
    *report = (struct report){.magic = REPORT_MAGIC, .run_id = args->run_id, .failed_case = NONE};
    struct scenario_report *cases = (void *)(report + 1);
    mmio = locate(args->dtb);
    if (!mmio || read_reg(CNPU_VERSION_OFFSET) != CNPU_MMIO_SHARED_VERSION
            || read_reg(CNPU_CORE_COUNT_OFFSET) != 4 || read_reg(CNPU_SHARED_SPM_BYTES_OFFSET) != SHARED_BYTES
            || read_reg(CNPU_SHARED_SPM_DMA_COUNT_OFFSET) != 2 || read_reg(CNPU_SHARED_SPM_DMA_BEAT_BYTES_OFFSET) != 32
            || read_reg(CNPU_SHARED_SPM_SLICE_COUNT_OFFSET) != 8
            || read_reg(CNPU_SHARED_SPM_SLICE_STRIPE_BYTES_OFFSET) != 64
            || read_reg(CNPU_GLOBAL_SYNC_EVENT_COUNT_OFFSET) != GLOBAL_EVENTS)
        return report->error = BAD_HARDWARE;
    if (read_reg(CNPU_GROUP_STATUS_OFFSET) != CNPU_JOB_IDLE)
        return CFOS_EXIT_DIRTY;
    shared_base = (uint64_t)read_reg(CNPU_SHARED_SPM_BASE_HI_OFFSET) << 32 | read_reg(CNPU_SHARED_SPM_BASE_LO_OFFSET);
    if (shared_base != SHARED_BASE)
        return report->error = BAD_HARDWARE;
    for (unsigned word = 1; word < 16; ++word)
        write_reg(CNPU_GROUP_CORE_MASK_OFFSET(word), 0);

    uint64_t start = cycle();
    for (unsigned id = 0; id < BINDING_COUNT; ++id) {
        unsigned model = bindings[id].model;
        const uint64_t values[SYMBOLS] = {
            [WEIGHTS] = (uintptr_t)weights + models[model].weight,
            [WORK] = (uintptr_t)work + models[model].work,
        };
        struct image image;
        int patched = update(id, model, values, LOAD, NULL, &image);
        if (patched < 0)
            return report->error = PATCH_FAILED;
        report->load_writes += patched;
    }
    report->load_cycles = cycle() - start;
    for (unsigned i = 0; i < SCENARIO_COUNT; ++i) {
        cases[i] = (struct scenario_report){0};
        int error = run_scenario(report, &cases[i], &scenarios[i], args);
        if (error) {
            report->failed_case = i;
            if (!report->error)
                report->error = error;
            report->total_cycles = cycle() - start;
            return error;
        }
        ++report->done;
    }
    report->total_cycles = cycle() - start;
    return 0;
}
