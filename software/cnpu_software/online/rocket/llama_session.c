#include "llama_session.h"
#include "cnpu_mmio.h"
#include "assets.h"

static uintptr_t context;

static uint32_t read(uintptr_t offset)
{
    return cnpu_mmio_read32(TARGET_MMIO_BASE + offset);
}

static void write(uintptr_t offset, uint32_t value)
{
    cnpu_mmio_write32(TARGET_MMIO_BASE + offset, value);
}

void llama_fence(void)
{
    __asm__ volatile ("fence iorw, iorw" ::: "memory");
}

uint64_t llama_cycle(void)
{
    uint64_t value;
    __asm__ volatile ("rdcycle %0" : "=r"(value));
    return value;
}

int llama_lease(unsigned mask, unsigned events)
{
    write(context + CNPU_CTX_LEASE_MASK(0), mask);
    write(context + CNPU_CTX_SPM_OFFSET, 0);
    write(context + CNPU_CTX_SPM_BYTES, mask ? LEASE_BYTES : 0);
    write(context + CNPU_CTX_EVENT_BASE, 0);
    write(context + CNPU_CTX_EVENT_COUNT, events);
    llama_fence();
    write(context + CNPU_CTX_COMMAND, CNPU_CTX_COMMIT_LEASE);
    llama_fence();
    return read(context + CNPU_CTX_RESULT) ? -1 : 0;
}

int llama_segment(const struct llama_assets *assets, const struct llama_segment *segment,
                  const uint64_t values[SYMBOLS], unsigned token)
{
    if (llama_lease(15, segment->event_count))
        return 1;
    for (unsigned core = 0; core < 4; ++core) {
        struct image image;
        if (llama_bind(assets, segment, values, core, &image))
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
    llama_fence();
    write(context + CNPU_CTX_COMMAND, CNPU_JOB_START);
    llama_fence();
    if (read(context + CNPU_CTX_RESULT))
        return 3;

    uint32_t status;
    uint64_t start = llama_cycle();
    int timeout = 0;
    while ((status = read(context + CNPU_CTX_STATUS)) == CNPU_JOB_BUSY) {
        uint64_t elapsed = llama_cycle() - start;
        if (timeout && elapsed > UINT64_C(50000000))
            return CFOS_EXIT_DIRTY;
        if (!timeout && elapsed > UINT64_C(2000000000)) {
            timeout = 1;
            write(context + CNPU_CTX_COMMAND, CNPU_CTX_ABORT);
            llama_fence();
            start = llama_cycle();
        }
    }
    if ((status != CNPU_JOB_DONE && status != CNPU_JOB_FAULT)
            || read(context + CNPU_CTX_ACTIVE_TOKEN) != token)
        return CFOS_EXIT_DIRTY;
    write(context + CNPU_CTX_COMMAND, CNPU_JOB_ACK);
    llama_fence();
    if (read(context + CNPU_CTX_STATUS) != CNPU_JOB_IDLE)
        return CFOS_EXIT_DIRTY;
    return !timeout && status == CNPU_JOB_DONE ? 0 : 4;
}

uint32_t llama_greedy(const uint16_t *logits)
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

int llama_start(uint64_t *shared)
{
    const uint64_t tag = (uint64_t)read(CNPU_CONTRACT_HI_OFFSET) << 32 | read(CNPU_CONTRACT_LO_OFFSET);
    *shared = (uint64_t)read(CNPU_SHARED_SPM_BASE_HI_OFFSET) << 32
                          | read(CNPU_SHARED_SPM_BASE_LO_OFFSET);
    context = read(CNPU_CTX_BASE_OFFSET);
    if (tag != TARGET_CONTRACT_TAG || *shared != SHARED_BASE || context != cnpu_core_offset(4))
        return 6;
    if (read(context + CNPU_CTX_STATUS) != CNPU_JOB_IDLE)
        return CFOS_EXIT_DIRTY;
    return 0;
}
