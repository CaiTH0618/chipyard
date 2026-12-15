#include <assert.h>
#include "experiment.c"

const uint8_t relocations[] = {0};
uint8_t programs[16];
const struct patch_group patch_groups[] = {{0}};
const struct binding bindings[] = {
    {.bytes = 8, .model = 0}, {.offset = 8, .bytes = 8, .model = 1},
};
const struct model models[] = {{.output_bytes = 32, .logits_bytes = 2},
                               {.output_bytes = 32, .logits_bytes = 2}};
const struct configuration configurations[] = {
    {0, 0, 1, 3, 2 << 20, 3}, {1, 1, 1, 1, 1 << 20, 1},
    {0, 2, 1, 2, 1 << 20, 2}, {1, 3, 1, 2, 2 << 20, 2},
};
const struct segment segments[] = {
    {NONE, {0, 0, 0, NONE}}, {NONE, {1, NONE, NONE, NONE}},
    {NONE, {0, 0, NONE, NONE}}, {NONE, {1, 1, NONE, NONE}},
};

static uint64_t now, deadline[2];
static uint64_t device_tag;
static uint32_t regs[2][64], status[2], owned[2], offset[2], bytes[2];
static unsigned donated, took, overlap_seen, peer_finished;
static int fail_donor;
static uint64_t cycle(void) { return ++now; }

static uint32_t read_reg(uintptr_t addr)
{
    ++now;
    if (addr == CNPU_CONTRACT_LO_OFFSET)
        return (uint32_t)device_tag;
    if (addr == CNPU_CONTRACT_HI_OFFSET)
        return (uint32_t)(device_tag >> 32);
    if (addr == CNPU_CTX_TERMINAL_MASK_OFFSET) {
        uint32_t mask = 0;
        for (unsigned i = 0; i < 2; ++i) {
            if (status[i] == CNPU_JOB_BUSY && now >= deadline[i]) {
                status[i] = !i && fail_donor ? CNPU_JOB_FAULT : CNPU_JOB_DONE;
                if (i)
                    ++peer_finished;
            }
            if (status[i] == CNPU_JOB_DONE || status[i] == CNPU_JOB_FAULT)
                mask |= 1u << i;
        }
        return mask;
    }
    unsigned i = (addr - context_base) / context_stride, reg = addr % context_stride;
    assert(i < 2);
    return reg == CNPU_CTX_STATUS ? status[i] : regs[i][reg / 4];
}

static void write_reg(uintptr_t addr, uint32_t value)
{
    ++now;
    if (addr < context_base)
        return;
    unsigned i = (addr - context_base) / context_stride, reg = addr % context_stride;
    assert(i < 2);
    uint32_t *r = regs[i];
    if (reg != CNPU_CTX_COMMAND) {
        r[reg / 4] = value;
        return;
    }
    r[CNPU_CTX_RESULT / 4] = 0;
    if (value == CNPU_CTX_COMMIT_LEASE) {
        uint32_t mask = r[CNPU_CTX_LEASE_MASK(0) / 4];
        uint32_t start = r[CNPU_CTX_SPM_OFFSET / 4], size = r[CNPU_CTX_SPM_BYTES / 4];
        assert(status[i] == CNPU_JOB_IDLE);
        if ((mask & owned[1 - i]) || overlap(start, size, offset[1 - i], bytes[1 - i])) {
            r[CNPU_CTX_RESULT / 4] = 1;
            return;
        }
        owned[i] = mask;
        offset[i] = start;
        bytes[i] = size;
        if (i == 0 && mask == 3 && status[1] == CNPU_JOB_BUSY)
            donated++;
        if (i == 1 && mask == 12)
            took++;
    } else if (value == CNPU_JOB_START) {
        assert(status[i] == CNPU_JOB_IDLE);
        assert(owned[i] == r[CNPU_CTX_RUN_MASK(0) / 4]);
        status[i] = CNPU_JOB_BUSY;
        r[CNPU_CTX_ACTIVE_TOKEN / 4] = r[CNPU_CTX_TOKEN / 4];
        if (i == 0 && owned[i] == 3 && status[1] == CNPU_JOB_BUSY)
            overlap_seen++;
        deadline[i] = now + (i ? 1500 : 120);
    } else {
        assert(value == CNPU_JOB_ACK && (status[i] == CNPU_JOB_DONE || status[i] == CNPU_JOB_FAULT));
        status[i] = CNPU_JOB_IDLE;
    }
}

int main(void)
{
    device_tag = 4;
    assert(!matches_hardware(TARGET_MMIO_BASE));
    device_tag = TARGET_CONTRACT_TAG ^ (UINT64_C(1) << 32);
    assert(!matches_hardware(TARGET_MMIO_BASE));
    device_tag = TARGET_CONTRACT_TAG;
    assert(matches_hardware(TARGET_MMIO_BASE));
    assert(!matches_hardware(TARGET_MMIO_BASE + 4));

    context_base = 0x5000;
    context_stride = 0x100;
    const struct scenario scenario = {
        .phase = {{{0, 7, 0, 0}, {1, 8, 2 << 20, 16}},
                  {{2, 3, 0, 0}, {3, 12, 1 << 20, 16}}},
        .warmup_iters = 1, .min_iters = 4, .switch_after = 2, .output = {0, 64},
    };
    uint8_t input[64] = {0}, output[128] = {0};
    const struct cfos_args args = {.input = input, .output = output};
    struct report report = {0};
    struct scenario_report result = {0};
    assert(run_scenario(&report, &result, &scenario, &args, NULL) == 0);
    assert(donated == 1 && took == 1 && overlap_seen > 0);
    assert(result.window.stream[0].completed_iters > result.window.stream[1].completed_iters);
    assert(result.phase[1].stream[1].completed_iters >= 2);
    assert(result.window.window_segments == result.window.stream[0].completed_segs +
                                            result.window.stream[1].completed_segs);
    assert(!owned[0] && !owned[1]);
    const struct stream outside = {0, 7, SHARED_POOL_BYTES - 32, 0};
    assert(!commit(0, &outside));
    assert(!owned[0]);

    const struct scenario online = {
        .phase = {{{2, 3, 0, 0}, {3, 12, 1 << 20, 16}}},
        .min_iters = 1, .output = {0, 64},
    };
    struct pair_stats pair = {0};
    result = (struct scenario_report){0};
    assert(run_scenario(&report, &result, &online, &args, &pair) == 0);
    for (unsigned i = 0; i < 2; ++i) {
        assert(result.window.stream[i].completed_iters == 1);
        assert(result.window.stream[i].completed_segs == 1);
    }
    assert(pair.overlap_observed && pair.done_cycles[0] < pair.done_cycles[1]);
    assert(pair.done_cycles[1] <= pair.elapsed_cycles && !owned[0] && !owned[1]);

    fail_donor = 1;
    peer_finished = 0;
    struct report fault = {0};
    struct scenario_report fault_result = {0};
    assert(run_scenario(&fault, &fault_result, &online, &args, &pair) == CONTEXT_FAULT);
    assert(fault.status == CNPU_JOB_FAULT && peer_finished == 1);
    assert(!owned[0] && !owned[1]);
}
