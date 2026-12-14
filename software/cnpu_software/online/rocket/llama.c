#include "cfos.h"
#include "cnpu_mmio.h"
#include "runtime.h"
#include "assets.h"

struct window {
    uint32_t start, count, input, expected, prefix, append;
};

extern const struct window windows[];
struct llama_segment {
    uint32_t event_count, roles[4];
};

extern const struct llama_segment segments[];
extern const struct binding bindings[];
extern const struct patch_group groups[];
extern const uint8_t weights[], relocations[];
extern uint8_t programs[];

_Alignas(64) static uint8_t work[WORK_BYTES];
_Alignas(64) static uint16_t logits[VOCAB];
static struct patch_state states[BINDING_COUNT];
static uintptr_t context;

static uint32_t read(uintptr_t offset)
{
    return cnpu_mmio_read32(TARGET_MMIO_BASE + offset);
}

static void write(uintptr_t offset, uint32_t value)
{
    cnpu_mmio_write32(TARGET_MMIO_BASE + offset, value);
}

static void fence(void)
{
    __asm__ volatile ("fence iorw, iorw" ::: "memory");
}

static uint64_t cycle(void)
{
    uint64_t value;
    __asm__ volatile ("rdcycle %0" : "=r"(value));
    return value;
}

static int lease(unsigned mask, unsigned events)
{
    write(context + CNPU_CTX_LEASE_MASK(0), mask);
    write(context + CNPU_CTX_SPM_OFFSET, 0);
    write(context + CNPU_CTX_SPM_BYTES, mask ? LEASE_BYTES : 0);
    write(context + CNPU_CTX_EVENT_BASE, 0);
    write(context + CNPU_CTX_EVENT_COUNT, events);
    fence();
    write(context + CNPU_CTX_COMMAND, CNPU_CTX_COMMIT_LEASE);
    fence();
    return read(context + CNPU_CTX_RESULT) ? -1 : 0;
}

static int run_segment(const struct llama_segment *segment, const uint64_t values[SYMBOLS], unsigned token)
{
    if (lease(15, segment->event_count))
        return 1;
    for (unsigned core = 0; core < 4; ++core) {
        uint32_t id = segment->roles[core];
        if (id >= BINDING_COUNT)
            return 2;
        const struct binding *binding = &bindings[id];
        struct image image = {programs + binding->offset, binding->bytes};
        if (binding->private_end > PRIVATE_SPM_BYTES || binding->shared_end > LEASE_BYTES
                || binding->event_need > segment->event_count
                || patch_image(image, groups + binding->group, binding->groups, relocations,
                               RELOCATION_BYTES, &states[id], values, LOAD | REQUEST | DYNAMIC) < 0)
            return 2;
        uint64_t address = (uintptr_t)image.data;
        uintptr_t reg = cnpu_core_offset(core) + CNPU_JOB_BASE_LO_OFFSET;
        write(reg, address);
        write(reg + 4, address >> 32);
        write(reg + 8, image.bytes);
    }
    write(context + CNPU_CTX_DMA_BYTES, 0);
    write(context + CNPU_CTX_RUN_MASK(0), 15);
    write(context + CNPU_CTX_TOKEN, token);
    fence();
    write(context + CNPU_CTX_COMMAND, CNPU_JOB_START);
    fence();
    if (read(context + CNPU_CTX_RESULT))
        return 3;

    uint32_t status;
    uint64_t start = cycle();
    int timeout = 0;
    while ((status = read(context + CNPU_CTX_STATUS)) == CNPU_JOB_BUSY) {
        uint64_t elapsed = cycle() - start;
        if (timeout && elapsed > UINT64_C(50000000))
            return CFOS_EXIT_DIRTY;
        if (!timeout && elapsed > UINT64_C(2000000000)) {
            timeout = 1;
            write(context + CNPU_CTX_COMMAND, CNPU_CTX_ABORT);
            fence();
            start = cycle();
        }
    }
    if ((status != CNPU_JOB_DONE && status != CNPU_JOB_FAULT)
            || read(context + CNPU_CTX_ACTIVE_TOKEN) != token)
        return CFOS_EXIT_DIRTY;
    write(context + CNPU_CTX_COMMAND, CNPU_JOB_ACK);
    fence();
    if (read(context + CNPU_CTX_STATUS) != CNPU_JOB_IDLE)
        return CFOS_EXIT_DIRTY;
    return !timeout && status == CNPU_JOB_DONE ? 0 : 4;
}

static uint32_t greedy(void)
{
    uint32_t best_id = NONE;
    int best = -32768;
    for (uint32_t id = 0; id < VOCAB; ++id) {
        uint16_t value = logits[id];
        int magnitude = value & 0x7fff;
        if (magnitude >= 0x7c00)
            return NONE;
        int key = value & 0x8000 ? -magnitude : magnitude;
        if (key > best) {
            best_id = id;
            best = key;
        }
    }
    return best_id;
}

int cfos_entry(const struct cfos_args *args)
{
    if (args->rank || args->active_harts != 1 || args->input_size != INPUT_BYTES
            || args->output_size != OUTPUT_BYTES || !args->input || !args->output)
        return 5;
    const uint64_t tag = (uint64_t)read(CNPU_CONTRACT_HI_OFFSET) << 32 | read(CNPU_CONTRACT_LO_OFFSET);
    const uint64_t shared = (uint64_t)read(CNPU_SHARED_SPM_BASE_HI_OFFSET) << 32
                          | read(CNPU_SHARED_SPM_BASE_LO_OFFSET);
    context = read(CNPU_CTX_BASE_OFFSET);
    if (tag != TARGET_CONTRACT_TAG || shared != SHARED_BASE || context != cnpu_core_offset(4))
        return 6;
    if (read(context + CNPU_CTX_STATUS) != CNPU_JOB_IDLE)
        return CFOS_EXIT_DIRTY;
    uint32_t *result = args->output;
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
        for (unsigned j = 0; j < window->count && !status; ++j)
            status = run_segment(&segments[window->start + j], values, ++token);
        if (!status) {
            result[i] = window->expected == NONE ? NONE : greedy();
            if (result[i] != window->expected)
                status = 8;
            else
                committed += window->append;
        }
    }
    if (status == CFOS_EXIT_DIRTY || lease(0, 0))
        return CFOS_EXIT_DIRTY;
    return status;
}
