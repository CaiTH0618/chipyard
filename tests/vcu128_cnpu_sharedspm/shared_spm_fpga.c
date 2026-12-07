#include "cnpu_mmio.h"
#include "protocol.h"
#include <stddef.h>

#define CNPU_BASE 0x10060000u
#define SHARED_SPM_BASE 0x30000000u
#define SHARED_SPM_BYTES 0x4000u
#define CYCLE_BUDGET UINT64_C(100000000)

/* Program images adapted from the CNPU SharedSPM Verilator smoke test. */
#define OP(code, payload) (((uint64_t)(payload) << 8) | (code))
#define WAIT(event, target) (((uint64_t)(target) << 32) | OP(0x11, event))
#define POST(event) OP(0x19, event)
#define WAIT_LOCAL(id, target) (((uint64_t)(target) << 32) | OP(0x10, id))
#define POST_LOCAL OP(0x18, 0)
#define IMAGE_HEADER(type, count) \
    { UINT64_C(0x0000000255504e43) | ((uint64_t)(count) << 48), offsetof(type, directory) }
#define ENTRY(type, kind, index, code) \
    { ((uint64_t)offsetof(type, code) << 32) | ((uint64_t)(index) << 16) | (kind), \
      sizeof(((type *)0)->code) }
#define COPY(type, member) OP(0x20, offsetof(type, member))

enum { READY0, READY1, FREE0, FREE1, RESULT0, RESULT1 };

struct descriptor {
    uint64_t bus_base;
    uint32_t spad_base;
    uint32_t bytes;
};

typedef struct {
    uint64_t header[2];
    uint64_t directory[4][2];
    uint64_t load0[6], load1[6], store0[4], store1[4];
    struct descriptor in[2][2], out[2][2];
} shared_image;

typedef struct {
    uint64_t header[2];
    uint64_t directory[2][2];
    uint64_t load[12], store[6];
    struct descriptor in[2][2], out[2];
} core_image;

#define SHARED_LOAD(index, ready) \
    { COPY(shared_image, in[index][0]), POST(ready), WAIT(FREE0, 1), WAIT(FREE1, 1), \
      COPY(shared_image, in[index][1]), POST(ready) }
#define SHARED_STORE(index, ready) \
    { WAIT(ready, 1), COPY(shared_image, out[index][0]), \
      WAIT(ready, 2), COPY(shared_image, out[index][1]) }

static shared_image shared_program = {
    .header = IMAGE_HEADER(shared_image, 4),
    /* Deliberately permute directory order and keep the two instances active. */
    .directory = {
        ENTRY(shared_image, 4, 1, store1), ENTRY(shared_image, 1, 1, load1),
        ENTRY(shared_image, 4, 0, store0), ENTRY(shared_image, 1, 0, load0),
    },
    .load0 = SHARED_LOAD(0, READY0),
    .load1 = SHARED_LOAD(1, READY1),
    .store0 = SHARED_STORE(0, RESULT0),
    .store1 = SHARED_STORE(1, RESULT1),
};

#define CORE_LOAD(round, free) \
    WAIT(READY0, (round) + 1), WAIT(READY1, (round) + 1), \
    COPY(core_image, in[round][0]), COPY(core_image, in[round][1]), POST(free), POST_LOCAL
#define CORE_STORE(round, result) \
    WAIT_LOCAL(1, (round) + 1), COPY(core_image, out[round]), POST(result)
#define CORE_PROGRAM(free, result) { \
    .header = IMAGE_HEADER(core_image, 2), \
    .directory = { ENTRY(core_image, 4, 0, store), ENTRY(core_image, 1, 0, load) }, \
    .load = { CORE_LOAD(0, free), CORE_LOAD(1, free) }, \
    .store = { CORE_STORE(0, result), CORE_STORE(1, result) } \
}
static core_image core_program[2] = {
    CORE_PROGRAM(FREE0, RESULT0), CORE_PROGRAM(FREE1, RESULT1)
};

__attribute__((used, section(".rodata.abi")))
const uint64_t cnpu_fpga_abi[] = {
    FPGA_ABI_MAGIC, FPGA_ABI_VERSION, HART_COUNT, sizeof(struct mailbox),
    INPUT_BYTES, OUTPUT_STRIDE, GUARD, ROUND_COUNT
};

static void fence(void)
{
    __asm__ volatile ("fence iorw, iorw" ::: "memory");
}

static uint64_t cycles(void)
{
    uint64_t value;
    __asm__ volatile ("csrr %0, mcycle" : "=r"(value));
    return value;
}

static uint32_t reg_read(unsigned offset)
{
    return cnpu_mmio_read32(CNPU_BASE + offset);
}

static void reg_write(unsigned offset, uint32_t value)
{
    cnpu_mmio_write32(CNPU_BASE + offset, value);
}

static void program_window(unsigned offset, const void *image, unsigned size)
{
    uintptr_t address = (uintptr_t)image;
    reg_write(offset, (uint32_t)address);
    reg_write(offset + 4, (uint32_t)(address >> 32));
    reg_write(offset + 8, size);
}

static int wait_signal(volatile uint64_t *signal)
{
    const uint64_t start = cycles();
    while (*signal == 0) {
        if (cycles() - start >= CYCLE_BUDGET)
            return 0;
    }
    fence();
    return 1;
}

static void publish(volatile struct mailbox *mailbox, enum test_state state)
{
    fence();
    mailbox->state = state;
    fence();
}

static void capture_fault(volatile struct mailbox *mailbox)
{
    mailbox->fault_cause = reg_read(CNPU_GROUP_FAULT_CAUSE_OFFSET);
    mailbox->fault_member = reg_read(CNPU_GROUP_FAULT_MEMBER_ID_OFFSET);
    mailbox->fault_subprogram = reg_read(CNPU_GROUP_FAULT_SUBPROGRAM_ID_OFFSET);
    mailbox->fault_pc = reg_read(CNPU_GROUP_FAULT_PC_OFFSET);
}

static unsigned run_group(volatile struct mailbox *mailbox)
{
    mailbox->stage = STAGE_CONFIG;
    if (reg_read(CNPU_VERSION_OFFSET) != CNPU_MMIO_SHARED_VERSION ||
        reg_read(CNPU_CORE_COUNT_OFFSET) != HART_COUNT ||
        reg_read(CNPU_SHARED_SPM_BASE_LO_OFFSET) != SHARED_SPM_BASE ||
        reg_read(CNPU_SHARED_SPM_BASE_HI_OFFSET) != 0 ||
        reg_read(CNPU_SHARED_SPM_BYTES_OFFSET) != SHARED_SPM_BYTES ||
        reg_read(CNPU_SHARED_SPM_SLICE_STRIPE_BYTES_OFFSET) != STRIPE ||
        reg_read(CNPU_SHARED_SPM_SLICE_COUNT_OFFSET) != 2 ||
        reg_read(CNPU_SHARED_SPM_DMA_COUNT_OFFSET) != 2)
        return ERR_CONFIG;

    mailbox->group_status = reg_read(CNPU_GROUP_STATUS_OFFSET);
    if (mailbox->group_status != CNPU_JOB_IDLE)
        return ERR_GROUP;

    for (unsigned core = 0; core < HART_COUNT; ++core) {
        for (unsigned round = 0; round < ROUND_COUNT; ++round) {
            for (unsigned chunk = 0; chunk < 2; ++chunk)
                core_program[core].in[round][chunk] = (struct descriptor) {
                    SHARED_SPM_BASE + chunk * CHUNK, round * TILE + chunk * CHUNK, CHUNK
                };
            unsigned offset = (1 + ROUND_COUNT * core + round) * TILE;
            core_program[core].out[round] = (struct descriptor) {
                SHARED_SPM_BASE + offset, round * TILE, TILE
            };
            shared_program.out[core][round] = (struct descriptor) {
                (uintptr_t)&__outputs[core][GUARD + round * TILE], offset, TILE
            };
        }
        program_window(cnpu_core_offset(core) + CNPU_JOB_BASE_LO_OFFSET,
                       &core_program[core], sizeof(core_program[core]));
    }
    for (unsigned chunk = 0; chunk < 2; ++chunk)
        for (unsigned round = 0; round < ROUND_COUNT; ++round)
            shared_program.in[chunk][round] = (struct descriptor) {
                (uintptr_t)&__input[round * TILE + chunk * CHUNK], chunk * CHUNK, CHUNK
            };

    program_window(CNPU_SHARED_JOB_BASE_LO_OFFSET, &shared_program, sizeof(shared_program));
    reg_write(CNPU_GROUP_CORE_MASK_OFFSET(0), (1u << HART_COUNT) - 1);
    reg_write(CNPU_GROUP_FLAGS_OFFSET, CNPU_GROUP_INCLUDE_SHARED);
    mailbox->stage = STAGE_GROUP;
    fence();
    reg_write(CNPU_GROUP_COMMAND_OFFSET, CNPU_JOB_START);
    fence();

    const uint64_t start = cycles();
    uint32_t status;
    do {
        status = reg_read(CNPU_GROUP_STATUS_OFFSET);
        if (status == CNPU_JOB_DONE || status == CNPU_JOB_FAULT)
            break;
    } while (cycles() - start < CYCLE_BUDGET);
    mailbox->group_status = status;
    fence();
    if (status == CNPU_JOB_FAULT)
        capture_fault(mailbox);
    if (status != CNPU_JOB_DONE && status != CNPU_JOB_FAULT)
        return ERR_GROUP;

    mailbox->stage = STAGE_ACK;
    reg_write(CNPU_GROUP_COMMAND_OFFSET, CNPU_JOB_ACK);
    fence();
    if (reg_read(CNPU_GROUP_STATUS_OFFSET) != CNPU_JOB_IDLE ||
        reg_read(cnpu_core_offset(0) + CNPU_JOB_STATUS_OFFSET) != CNPU_JOB_IDLE ||
        reg_read(cnpu_core_offset(1) + CNPU_JOB_STATUS_OFFSET) != CNPU_JOB_IDLE)
        return ERR_ACK;
    return status == CNPU_JOB_DONE ? 0 : ERR_GROUP;
}

static unsigned verify_output(unsigned hart, volatile struct mailbox *mailbox)
{
    mailbox->stage = STAGE_VERIFY;
    for (unsigned i = 0; i < OUTPUT_STRIDE; ++i) {
        unsigned expected = (i < GUARD || i >= GUARD + INPUT_BYTES)
            ? 0xA0u + hart : __input[i - GUARD];
        unsigned actual = __outputs[hart][i];
        if (actual != expected) {
            mailbox->offset = i;
            mailbox->expected = expected;
            mailbox->actual = actual;
            return ERR_OUTPUT;
        }
    }
    mailbox->checked_bytes = OUTPUT_STRIDE;
    return 0;
}

void rocket_main(uint64_t hart)
{
    volatile struct mailbox *mailbox = &__mailboxes[hart];
    mailbox->hart = hart;
    mailbox->stage = STAGE_BOOT;
    publish(mailbox, STATE_RUNNING);

    unsigned error;
    if (hart == 0) {
        fence();
        __sync.initialized = 1;
        error = wait_signal(&__sync.secondary_ready) ? run_group(mailbox) : ERR_SYNC;
        fence();
        __sync.group_result = error ? STATE_FAIL : STATE_PASS;
    } else {
        error = ERR_SYNC;
        if (wait_signal(&__sync.initialized)) {
            __sync.secondary_ready = 1;
            fence();
            if (wait_signal(&__sync.group_result))
                error = __sync.group_result == STATE_PASS ? 0 : ERR_GROUP;
        }
    }
    if (!error)
        error = verify_output(hart, mailbox);
    mailbox->error = error;
    publish(mailbox, error ? STATE_FAIL : STATE_PASS);
}

void rocket_trap(uint64_t hart, uint64_t mcause, uint64_t mepc, uint64_t mtval)
{
    volatile struct mailbox *mailbox = &__mailboxes[hart];
    mailbox->hart = hart;
    mailbox->mcause = mcause;
    mailbox->mepc = mepc;
    mailbox->mtval = mtval;
    publish(mailbox, STATE_TRAP);
}
