/* Bare-metal timing of the production attention generator and four-core submission. */
#include <stdint.h>
#include "cnpu_contract.h"
#include "serve_llama_attention.h"

#define HBM UINT64_C(0x200000000)
#define CNPU UINT64_C(0x10060000)
#define WORK (HBM + 0x100000)
#define LUT (HBM + 0x100)
#define REPORT (HBM + 0x40)

static uint64_t cycle(void)
{
    uint64_t result;
    asm volatile("rdcycle %0" : "=r"(result));
    return result;
}

static volatile uint32_t *reg(uint64_t address)
{
    return (volatile uint32_t *)(uintptr_t)address;
}

void run_attention(void)
{
    void *packed_k = (void *)(uintptr_t)(HBM + 0x400000);
    unsigned packed_through = WARM_CACHE ? PREFIX : 0;
    unsigned keys = PREFIX + ROWS;
    const uint32_t offsets[] = {0, ROWS * 4096, ROWS * 4096 + keys * 1024,
                                ROWS * 4096 + keys * 2048};
    uint64_t context = CNPU + CNPU_CORE_WINDOW_BASE + 4 * CNPU_CORE_WINDOW_STRIDE;
    volatile uint64_t *report = (volatile uint64_t *)(uintptr_t)REPORT;
    struct image images[4];
    uint64_t start = cycle();
    unsigned error = llama_attention_prepare(PREFIX, ROWS, LUT, images);
    uint64_t prepared = cycle();
    if (!error)
        llama_attention_bind_cached(WORK, offsets, packed_k, &packed_through);
    uint64_t bound = cycle();
    if (!error) {
        *reg(context + CNPU_CTX_LEASE_MASK_BASE) = 15;
        *reg(context + CNPU_CTX_SPM_OFFSET) = 0;
        *reg(context + CNPU_CTX_SPM_BYTES) = 0;
        *reg(context + CNPU_CTX_EVENT_BASE) = 0;
        *reg(context + CNPU_CTX_EVENT_COUNT) = 0;
        *reg(context + CNPU_CTX_COMMAND) = CNPU_CTX_COMMIT_LEASE;
        error = *reg(context + CNPU_CTX_RESULT);
    }
    uint64_t submit = cycle();
    if (!error) {
        for (unsigned core = 0; core < 4; ++core) {
            uint64_t window = CNPU + CNPU_CORE_WINDOW_BASE + core * CNPU_CORE_WINDOW_STRIDE;
            uint64_t image = (uintptr_t)images[core].data;
            *reg(window + CNPU_JOB_BASE_LO_OFFSET) = image;
            *reg(window + CNPU_JOB_BASE_HI_OFFSET) = image >> 32;
            *reg(window + CNPU_JOB_BYTES_OFFSET) = images[core].bytes;
        }
        asm volatile("fence iorw, iorw" ::: "memory");
        *reg(context + CNPU_CTX_RUN_MASK_BASE) = 15;
        *reg(context + CNPU_CTX_TOKEN) = 1;
        *reg(context + CNPU_CTX_COMMAND) = CNPU_JOB_START;
        unsigned status;
        do {
            status = *reg(context + CNPU_CTX_STATUS);
        } while (status == CNPU_JOB_BUSY);
        if (status != CNPU_JOB_DONE)
            error = *reg(context + CNPU_CTX_FAULT_CAUSE) | 0x100;
        else {
            *reg(context + CNPU_CTX_COMMAND) = CNPU_JOB_ACK;
            if (*reg(context + CNPU_CTX_STATUS) != CNPU_JOB_IDLE)
                error = 0x200;
        }
    }
    uint64_t finished = cycle();
    report[1] = prepared - start;
    report[2] = bound - prepared;
    report[3] = finished - submit;
    report[4] = finished - start;
    report[5] = error;
    asm volatile("fence iorw, iorw" ::: "memory");
    report[0] = 1;
}
