#include "cfos.h"
#include "cnpu_mmio.h"
#include "membw_target.h"
#include <libfdt.h>
#include <string.h>

enum error { BAD_PLAN = 1, BAD_HARDWARE, REJECTED, DMA_FAULT, TIMEOUT, DATA_MISMATCH };
enum { CONTEXTS = MEMBW_CONTEXT_COUNT, CORES = MEMBW_CORE_COUNT };
static const uint64_t job_timeout = UINT64_C(1000000000);
static const uint64_t drain_timeout = UINT64_C(50000000);
_Alignas(64) static uint8_t arena[MEMBW_ARENA_BYTES];

struct image { uint32_t offset, bytes, patch_offset, patches; };
struct job { uint32_t gap, overlap, flush_offset, flush_count; struct image images[CORES]; };
struct plan {
    uint32_t magic, bytes, rounds, count[CONTEXTS], offset, pointer, nodes;
    uint32_t check_offset, checks, seed, reserved;
};
struct patch { uint32_t field, address; };

struct stream_report {
    uint64_t rounds, cycles[MEMBW_MAX_ROUNDS], stages[MEMBW_MAX_JOBS];
};
struct report {
    uint64_t magic, error, fault, elapsed, pointer_sum, checked, flush_cycles;
    struct stream_report stream[CONTEXTS];
};
_Static_assert(sizeof(struct plan) == 48 && sizeof(struct job) == 80 && sizeof(struct patch) == 8,
               "benchmark input ABI");
_Static_assert(sizeof(struct report) == (7 + CONTEXTS * (1 + MEMBW_MAX_ROUNDS + MEMBW_MAX_JOBS)) * 8,
               "benchmark output ABI");

struct stream {
    const struct job *jobs;
    unsigned count, mask, leased, active, token, step;
    uint64_t submitted, stage_start, round_start;
};
static uintptr_t mmio, context_base, l2_flush;
static unsigned next_token;

#ifdef MEMBW_TEST_MMIO
#include "membw_test_mmio.h"
#else
static inline uint64_t cycle(void)
{
    uint64_t now;
    __asm__ volatile ("rdcycle %0" : "=r"(now));
    return now;
}

static void fence(void)
{
    __asm__ volatile ("fence iorw, iorw" ::: "memory");
}

static uint32_t read_reg(uintptr_t offset) { return cnpu_mmio_read32(mmio + offset); }
static void write_reg(uintptr_t offset, uint32_t val) { cnpu_mmio_write32(mmio + offset, val); }
static void write_flush(uint32_t address) { cnpu_mmio_write32(l2_flush, address); }
#endif

static uintptr_t context(unsigned i) { return context_base + i * CNPU_CTX_STRIDE; }

static uintptr_t locate(const void *dtb, const char *compatible, uintptr_t minimum_span)
{
    if (!dtb || fdt_check_header(dtb))
        return 0;
    int node = fdt_node_offset_by_compatible(dtb, -1, compatible);
    if (node < 0)
        return 0;
    int parent = fdt_parent_offset(dtb, node);
    if (parent < 0)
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
    return !(base & 3) && span >= minimum_span ? base : 0;
}

static int region(uint32_t offset, uint64_t size, uint32_t extent, unsigned alignment)
{
    return !(offset % alignment) && offset <= extent && size <= extent - offset;
}

static unsigned mask_of(const struct job *job)
{
    unsigned mask = 0;
    for (unsigned core = 0; core < CORES; ++core)
        if (job->images[core].bytes)
            mask |= 1u << core;
    return mask;
}

static int relocate(uint8_t *input, const struct plan *plan, const struct stream *stream,
                    uint32_t payload_start, unsigned *needs_flush)
{
    for (unsigned step = 0; step < stream->count; ++step) {
        const struct job *job = &stream->jobs[step];
        if (job->overlap > 1 || job->gap > job_timeout || mask_of(job) != stream->mask
                || job->flush_offset < payload_start
                || !region(job->flush_offset, (uint64_t)job->flush_count * 4, plan->check_offset, 4))
            return 0;
        const uint32_t *flush = (const void *)(input + job->flush_offset);
        for (unsigned k = 0; k < job->flush_count; ++k)
            if (!region(flush[k], 64, sizeof(arena), 64))
                return 0;
        *needs_flush |= job->flush_count != 0;
        for (unsigned core = 0; core < CORES; ++core) {
            const struct image *image = &job->images[core];
            if (!image->bytes)
                continue;
            if (image->offset < payload_start || !region(image->offset, image->bytes, plan->bytes, 8)
                    || image->patch_offset < image->offset + image->bytes
                    || !region(image->patch_offset, (uint64_t)image->patches * sizeof(struct patch), plan->bytes, 4))
                return 0;
            uint8_t *program = input + image->offset;
            const struct patch *patches = (const void *)(input + image->patch_offset);
            for (unsigned k = 0; k < image->patches; ++k) {
                uint32_t field = patches[k].field;
                if (!region(field, 16, image->bytes, 8))
                    return 0;
                uint32_t address = patches[k].address & UINT32_C(0x7fffffff);
                unsigned from_seed = patches[k].address >> 31;
                uint32_t size = *(const uint32_t *)(program + field + 12);
                uint32_t local = *(const uint32_t *)(program + field + 8);
                if (!size || size % 32 || !region(local, size, MEMBW_SPAD_BYTES, 32)
                        || (from_seed && step)
                        || !region(address, size, from_seed ? MEMBW_TILE : sizeof(arena), 32))
                    return 0;
                uintptr_t base = from_seed ? (uintptr_t)(input + plan->seed) : (uintptr_t)arena;
                *(uint64_t *)(program + field) = base + address;
            }
        }
    }
    return 1;
}

static int lease(unsigned i, unsigned mask)
{
    uintptr_t ctx = context(i);
    write_reg(ctx + CNPU_CTX_LEASE_MASK(0), mask);
    write_reg(ctx + CNPU_CTX_SPM_OFFSET, 0);
    write_reg(ctx + CNPU_CTX_SPM_BYTES, 0);
    write_reg(ctx + CNPU_CTX_EVENT_BASE, 0);
    write_reg(ctx + CNPU_CTX_EVENT_COUNT, 0);
    fence();
    write_reg(ctx + CNPU_CTX_COMMAND, CNPU_CTX_COMMIT_LEASE);
    fence();
    return !read_reg(ctx + CNPU_CTX_RESULT);
}

static int launch(unsigned i, struct stream *stream, const struct job *job, uint8_t *input)
{
    uintptr_t ctx = context(i);
    for (unsigned core = 0; core < CORES; ++core) {
        const struct image *image = &job->images[core];
        if (!image->bytes)
            continue;
        uintptr_t addr = (uintptr_t)(input + image->offset);
        uintptr_t reg = cnpu_core_offset(core) + CNPU_JOB_BASE_LO_OFFSET;
        write_reg(reg, (uint32_t)addr);
        write_reg(reg + 4, addr >> 32);
        write_reg(reg + 8, image->bytes);
    }
    write_reg(ctx + CNPU_CTX_DMA_BYTES, 0);
    write_reg(ctx + CNPU_CTX_RUN_MASK(0), stream->mask);
    stream->token = ++next_token;
    write_reg(ctx + CNPU_CTX_TOKEN, stream->token);
    fence();
    write_reg(ctx + CNPU_CTX_COMMAND, CNPU_JOB_START);
    fence();
    if (read_reg(ctx + CNPU_CTX_RESULT))
        return REJECTED;
    stream->active = 1;
    stream->submitted = cycle();
    return 0;
}

static int finish(unsigned i, struct stream *stream, struct report *out, uint32_t status)
{
    uintptr_t ctx = context(i);
    if (read_reg(ctx + CNPU_CTX_ACTIVE_TOKEN) != stream->token)
        return CFOS_EXIT_DIRTY;
    if (status == CNPU_JOB_FAULT && !out->fault)
        out->fault = read_reg(ctx + CNPU_CTX_FAULT_CAUSE);
    fence();
    write_reg(ctx + CNPU_CTX_COMMAND, CNPU_JOB_ACK);
    fence();
    if (read_reg(ctx + CNPU_CTX_STATUS) != CNPU_JOB_IDLE)
        return CFOS_EXIT_DIRTY;
    stream->active = 0;
    return status == CNPU_JOB_DONE ? 0 : DMA_FAULT;
}

static int terminal(uint32_t status)
{
    return status == CNPU_JOB_DONE || status == CNPU_JOB_FAULT;
}

static int release(struct stream streams[CONTEXTS], struct report *out)
{
    for (unsigned i = 0; i < CONTEXTS; ++i) {
        struct stream *stream = &streams[i];
        if (!stream->leased)
            continue;
        if (stream->active) {
            uintptr_t ctx = context(i);
            if (!terminal(read_reg(ctx + CNPU_CTX_STATUS))) {
                write_reg(ctx + CNPU_CTX_COMMAND, CNPU_CTX_ABORT);
                fence();
            }
            uint64_t started = cycle();
            uint32_t status;
            while (!terminal(status = read_reg(ctx + CNPU_CTX_STATUS)))
                if (cycle() - started >= drain_timeout)
                    return CFOS_EXIT_DIRTY;
            if (finish(i, stream, out, status) == CFOS_EXIT_DIRTY)
                return CFOS_EXIT_DIRTY;
        }
        if (!lease(i, 0))
            return CFOS_EXIT_DIRTY;
    }
    return 0;
}

static int pointer_chase(const struct plan *plan, const uint8_t *input, struct report *out)
{
    const uint8_t *chain = input + plan->pointer;
    uint64_t start = cycle();
    for (unsigned round = 0; round < plan->rounds; ++round) {
        uint64_t begin = cycle(), sum = 0;
        uint32_t node = 0;
        for (unsigned n = 0; n < plan->nodes; ++n) {
            node = *(const volatile uint32_t *)(chain + (uint64_t)node * 64);
            if (node >= plan->nodes)
                return DATA_MISMATCH;
            sum += node;
        }
        if (node || sum != (uint64_t)plan->nodes * (plan->nodes - 1) / 2)
            return DATA_MISMATCH;
        out->pointer_sum += sum;
        out->stream[0].cycles[round] = cycle() - begin;
        ++out->stream[0].rounds;
    }
    out->elapsed = cycle() - start;
    return 0;
}

static void flush_lines(const struct job *job, const uint8_t *input, struct report *out)
{
    if (!job->flush_count)
        return;
    uint64_t start = cycle();
    const uint32_t *offsets = (const void *)(input + job->flush_offset);
    /* The InclusiveCache Flush32 register takes the physical address shifted by four. */
    for (unsigned i = 0; i < job->flush_count; ++i)
        write_flush(((uintptr_t)arena + offsets[i]) >> 4);
    fence();
    out->flush_cycles += cycle() - start;
}

static int measure(struct stream streams[CONTEXTS], const struct plan *plan, uint8_t *input, struct report *out)
{
    uint64_t started = cycle();
    unsigned outstanding_streams = 0;
    for (unsigned i = 0; i < CONTEXTS; ++i)
        if (streams[i].leased) {
            streams[i].stage_start = started + (i ? plan->offset : 0);
            streams[i].round_start = streams[i].stage_start;
            streams[i].step = 1;
            ++outstanding_streams;
        }
    while (outstanding_streams) {
        for (unsigned i = 0; i < CONTEXTS; ++i) {
            struct stream *s = &streams[i];
            struct stream_report *r = &out->stream[i];
            if (!s->leased || r->rounds == plan->rounds)
                continue;
            const struct job *job = &s->jobs[s->step];
            uint64_t now = cycle();
            if (s->active) {
                uint32_t status = read_reg(context(i) + CNPU_CTX_STATUS);
                if (!terminal(status)) {
                    if (now - s->submitted >= job_timeout)
                        return TIMEOUT;
                    continue;
                }
                if (status == CNPU_JOB_DONE && job->overlap && now - s->submitted < job->gap)
                    continue;
                int error = finish(i, s, out, status);
                if (error)
                    return error;
                flush_lines(job, input, out);
                now = cycle();
                r->stages[s->step - 1] += now - s->stage_start;
                s->stage_start = now;
                if (++s->step == s->count) {
                    r->cycles[r->rounds++] = now - s->round_start;
                    s->round_start = now;
                    s->step = 1;
                    if (r->rounds == plan->rounds)
                        --outstanding_streams;
                }
            } else if (now >= s->stage_start + (job->overlap ? 0 : job->gap)) {
                int error = launch(i, s, job, input);
                if (error)
                    return error;
            }
        }
    }
    out->elapsed = cycle() - started;
    return 0;
}

static int run_case(const struct cfos_args *args)
{
    if (args->rank || args->active_harts != 1 || !args->input || !args->output
            || args->input_size < sizeof(struct plan) || args->output_size != sizeof(struct report)
            || (((uintptr_t)args->input | (uintptr_t)args->output) & 63))
        return BAD_PLAN;

    uint8_t *input = (uint8_t *)args->input;
    const struct plan *plan = (const void *)input;
    struct report *out = args->output;
    out->magic = MEMBW_PLAN_MAGIC;
    if (plan->magic != MEMBW_PLAN_MAGIC || plan->bytes != args->input_size || plan->reserved
            || !plan->rounds || plan->rounds > MEMBW_MAX_ROUNDS || plan->offset > job_timeout)
        return out->error = BAD_PLAN;

    if (plan->nodes) {
        if (plan->count[0] || plan->count[1] || plan->checks || plan->seed || plan->pointer < sizeof(*plan)
                || !region(plan->pointer, (uint64_t)plan->nodes * 64, plan->bytes, 64))
            return out->error = BAD_PLAN;
        return out->error = pointer_chase(plan, input, out);
    }
    if (plan->count[0] < 2 || plan->count[0] > MEMBW_MAX_JOBS + 1 || plan->count[1] == 1
            || plan->count[1] > MEMBW_MAX_JOBS + 1 || plan->pointer)
        return out->error = BAD_PLAN;
    uint32_t payload_start = sizeof(*plan) + (plan->count[0] + plan->count[1]) * sizeof(struct job);
    if (plan->check_offset < payload_start
            || !region(plan->check_offset, (uint64_t)plan->checks * 4, plan->bytes, 4)
            || plan->seed < plan->check_offset + plan->checks * 4
            || !region(plan->seed, MEMBW_TILE, plan->bytes, 64))
        return out->error = BAD_PLAN;
    const uint32_t *checks = (const void *)(input + plan->check_offset);
    for (unsigned i = 0; i < plan->checks; ++i)
        if (!region(checks[i], 8, sizeof(arena), 8))
            return out->error = BAD_PLAN;

    struct stream streams[CONTEXTS];
    const struct job *jobs = (const void *)(plan + 1);
    unsigned used = 0, needs_flush = 0;
    for (unsigned i = 0; i < CONTEXTS; ++i) {
        struct stream *s = &streams[i];
        unsigned count = plan->count[i];
        unsigned mask = count ? mask_of(jobs) : 0;
        *s = (struct stream){ .jobs = jobs, .count = count, .mask = mask };
        if (count && (!mask || (mask & used) || !relocate(input, plan, s, payload_start, &needs_flush)))
            return out->error = BAD_PLAN;
        used |= mask;
        jobs += count;
    }

    mmio = locate(args->dtb, "cnpu-control", cnpu_core_offset(CORES) + CONTEXTS * CNPU_CTX_STRIDE);
    if (mmio != MEMBW_MMIO_BASE || read_reg(CNPU_CONTRACT_LO_OFFSET) != (uint32_t)MEMBW_CONTRACT_TAG
            || read_reg(CNPU_CONTRACT_HI_OFFSET) != (uint32_t)(MEMBW_CONTRACT_TAG >> 32)
            || read_reg(CNPU_CTX_COUNT_OFFSET) != CONTEXTS || read_reg(CNPU_CTX_STRIDE_OFFSET) != CNPU_CTX_STRIDE)
        return out->error = BAD_HARDWARE;
    context_base = read_reg(CNPU_CTX_BASE_OFFSET);
    if (context_base != cnpu_core_offset(CORES))
        return out->error = BAD_HARDWARE;
    if (needs_flush) {
        const uintptr_t cache = locate(args->dtb, "sifive,inclusivecache0", 0x244);
        if (!cache || ((uintptr_t)(arena + sizeof(arena) - 1) >> 4) > UINT32_MAX)
            return out->error = BAD_HARDWARE;
        l2_flush = cache + 0x240;
    }
    for (unsigned i = 0; i < CONTEXTS; ++i)
        if (read_reg(context(i) + CNPU_CTX_STATUS) != CNPU_JOB_IDLE)
            return CFOS_EXIT_DIRTY;

    int error = 0;
    for (unsigned i = 0; i < CONTEXTS && !error; ++i) {
        struct stream *s = &streams[i];
        if (!s->count)
            continue;
        if (!lease(i, s->mask)) {
            error = REJECTED;
            break;
        }
        s->leased = 1;
        error = launch(i, s, s->jobs, input);
        if (!error) {
            uint32_t status;
            while (!terminal(status = read_reg(context(i) + CNPU_CTX_STATUS))) {
                if (cycle() - s->submitted >= job_timeout) {
                    error = TIMEOUT;
                    break;
                }
            }
            if (!error)
                error = finish(i, s, out, status);
        }
    }
    if (!error)
        error = measure(streams, plan, input, out);
    if (error == CFOS_EXIT_DIRTY)
        return error;
    int cleanup = release(streams, out);
    if (cleanup)
        return cleanup;
    if (!error) {
        fence();
        for (unsigned i = 0; i < plan->checks; ++i) {
            if (*(const volatile uint64_t *)(arena + checks[i]) != MEMBW_SEED_WORD) {
                error = DATA_MISMATCH;
                break;
            }
            ++out->checked;
        }
    }
    out->error = (unsigned)error;
    return error;
}


struct membw_case { unsigned offset, size; };
#include "membw_cases.h"
extern const uint8_t *asset_base;
const uint8_t *registry_membw(uint64_t *bytes);
_Alignas(64) static uint8_t payload[MEMBW_BUFFER_BYTES];

unsigned membw_bench_prepare(unsigned id)
{
    if (id >= sizeof(membw_cases) / sizeof(membw_cases[0]))
        return 0;
    struct membw_case entry = membw_cases[id];
    uint64_t capacity;
    const uint8_t *membw_payloads = registry_membw(&capacity);
    if (entry.offset > capacity || entry.size > capacity - entry.offset)
        return 0;
    memcpy(payload, membw_payloads + entry.offset, entry.size);
    return entry.size;
}

int membw_bench(const struct cfos_args *args, unsigned bytes, void *output, unsigned capacity)
{
    if (!bytes || bytes > sizeof(payload) || capacity < sizeof(struct report))
        return BAD_PLAN;
    struct cfos_args io = *args;
    io.input = payload;
    io.input_size = bytes;
    io.output = output;
    io.output_size = sizeof(struct report);
    *(struct report *)output = (struct report){0};
    return run_case(&io);
}

unsigned membw_bench_report_bytes(void)
{
    return sizeof(struct report);
}
