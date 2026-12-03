#include "cnpu_mmio.h"
#include "cfos.h"
#include "mlp_test_assets.h"

#include <libfdt.h>

#include <stddef.h>
#include <string.h>

#define BATCH_SIZE 4u
#define TILE_COLS 4u
#define CLEANUP_TIMEOUT_CYCLES 20000000u
#define NO_GROUP UINT32_MAX

enum failure { SUCCESS, INVALID_ARGS, UNSUPPORTED, NOT_IDLE, GROUP_FAULT, GROUP_TIMEOUT, ACK_TIMEOUT };

struct report {
    uint8_t magic[8];
    uint64_t run_id, group_cycles, elapsed_cycles;
    uint32_t samples, classes, completed, groups;
    uint32_t error, status, cause, member, subprogram, pc, failed_group, reserved;
};

_Static_assert(sizeof(struct report) == 80, "Host report ABI");

static uintptr_t cnpu_base;
#define DMA_BEAT_BYTES 16u
#define DMA_DESCRIPTOR_BYTES 16u
#ifndef GROUP_TIMEOUT_CYCLES
#define GROUP_TIMEOUT_CYCLES 20000000u
#endif
_Static_assert(GROUP_TIMEOUT_CYCLES > 0, "group timeout must be positive");

extern uint8_t mlp_core0_program[], mlp_core1_program[], mlp_shared_program[];
extern const uint8_t mlp_params[];

struct program {
    uint8_t *image;
    unsigned bytes;
    unsigned descriptor_offset;
};

static const struct program core_programs[MLP_CORE_COUNT] = {
    {mlp_core0_program, MLP_CORE0_PROGRAM_BYTES, MLP_CORE0_DESCRIPTOR_OFFSET},
    {mlp_core1_program, MLP_CORE1_PROGRAM_BYTES, MLP_CORE1_DESCRIPTOR_OFFSET},
};
static const struct program shared_program = {
    mlp_shared_program, MLP_SHARED_PROGRAM_BYTES, MLP_SHARED_DESCRIPTOR_OFFSET
};

_Alignas(64) static volatile uint16_t output[MLP_CORE_COUNT][MLP_OUTPUT_BYTES / sizeof(uint16_t)];

static uint64_t cycle(void)
{
    uint64_t value;
    __asm__ volatile ("rdcycle %0" : "=r"(value));
    return value;
}

static void io_fence(void)
{
    __asm__ volatile ("fence iorw, iorw" ::: "memory");
}

static uint32_t reg_read(uintptr_t offset)
{
    return cnpu_mmio_read32(cnpu_base + offset);
}

static void reg_write(uintptr_t offset, uint32_t value)
{
    cnpu_mmio_write32(cnpu_base + offset, value);
}

static void set_bus_base(const struct program *program, size_t descriptor, uint64_t address)
{
    memcpy(program->image + program->descriptor_offset + descriptor * DMA_DESCRIPTOR_BYTES,
           &address, sizeof(address));
}

static void configure_program(uintptr_t base_register, const struct program *program)
{
    const uint64_t address = (uintptr_t)program->image;
    reg_write(base_register, (uint32_t)address);
    reg_write(base_register + 4, (uint32_t)(address >> 32));
    reg_write(base_register + 8, program->bytes);
}

static int configure_group(void)
{
    if (reg_read(CNPU_VERSION_OFFSET) != CNPU_MMIO_SHARED_VERSION ||
        reg_read(CNPU_CORE_COUNT_OFFSET) != MLP_CORE_COUNT ||
        reg_read(CNPU_SHARED_SPM_BYTES_OFFSET) < MLP_SHARED_SPAN_BYTES ||
        reg_read(CNPU_SHARED_SPM_DMA_COUNT_OFFSET) < MLP_SHARED_DMA_COUNT ||
        reg_read(CNPU_SHARED_SPM_DMA_BEAT_BYTES_OFFSET) != DMA_BEAT_BYTES ||
        reg_read(CNPU_GLOBAL_SYNC_EVENT_COUNT_OFFSET) < MLP_SHARED_EVENT_COUNT)
        return UNSUPPORTED;
    if (reg_read(CNPU_GROUP_STATUS_OFFSET) != CNPU_JOB_IDLE)
        return NOT_IDLE;
    for (unsigned core = 0; core < MLP_CORE_COUNT; ++core) {
        if (reg_read(cnpu_core_offset(core) + CNPU_JOB_STATUS_OFFSET) != CNPU_JOB_IDLE)
            return NOT_IDLE;
    }

    const uint64_t shared_base = ((uint64_t)reg_read(CNPU_SHARED_SPM_BASE_HI_OFFSET) << 32)
                               | reg_read(CNPU_SHARED_SPM_BASE_LO_OFFSET);
    const size_t shared_reads = sizeof(shared_slot_offsets) / sizeof(shared_slot_offsets[0]);
    for (unsigned core = 0; core < MLP_CORE_COUNT; ++core) {
        uintptr_t window = cnpu_core_offset(core);
        const struct program *program = &core_programs[core];
        for (size_t i = 0; i < shared_reads; ++i)
            set_bus_base(program, i + 1, shared_base + shared_slot_offsets[i]);
        set_bus_base(program, shared_reads + 1, (uintptr_t)output[core]);
        configure_program(window + CNPU_JOB_BASE_LO_OFFSET, program);
    }

    for (size_t i = 0; i < sizeof(param_offsets) / sizeof(param_offsets[0]); ++i)
        set_bus_base(&shared_program, i, (uintptr_t)(mlp_params + param_offsets[i]));
    configure_program(CNPU_SHARED_JOB_BASE_LO_OFFSET, &shared_program);
    reg_write(CNPU_GROUP_CORE_MASK_OFFSET(0), (1u << MLP_CORE_COUNT) - 1);
    reg_write(CNPU_GROUP_FLAGS_OFFSET, CNPU_GROUP_INCLUDE_SHARED);
    return 0;
}

static uint64_t read_cells(const fdt32_t *cells, int count)
{
    uint64_t value = 0;
    for (int i = 0; i < count; ++i)
        value = (value << 32) | fdt32_to_cpu(cells[i]);
    return value;
}

static uintptr_t locate_cnpu(const void *dtb)
{
    if (!dtb || fdt_check_header(dtb) ||
        fdt_node_offset_by_compatible(dtb, -1, "cnpu-shared-spm") < 0)
        return 0;

    const int node = fdt_node_offset_by_compatible(dtb, -1, "cnpu-control");
    if (node < 0)
        return 0;
    const int parent = fdt_parent_offset(dtb, node);
    if (parent < 0)
        return 0;
    const int addr_cells = fdt_address_cells(dtb, parent);
    const int size_cells = fdt_size_cells(dtb, parent);
    int length;
    const fdt32_t *reg = fdt_getprop(dtb, node, "reg", &length);
    if (!reg || addr_cells < 1 || addr_cells > 2 || size_cells < 1 || size_cells > 2 ||
        length < (addr_cells + size_cells) * (int)sizeof(*reg))
        return 0;

    /* The Chipyard soc bus maps this MMIO window directly. */
    const uint64_t base = read_cells(reg, addr_cells);
    const uint64_t span = read_cells(reg + addr_cells, size_cells);
    const uint64_t required = cnpu_core_offset(MLP_CORE_COUNT - 1) + CNPU_FAULT_PC_OFFSET + 4;
    return (base & 3) || span < required || base > UINTPTR_MAX - required ? 0 : base;
}

static uint32_t wait_for(uint32_t first, uint32_t second, uint64_t timeout)
{
    const uint64_t start = cycle();
    uint32_t status;
    do {
        status = reg_read(CNPU_GROUP_STATUS_OFFSET);
    } while (status != first && status != second && cycle() - start < timeout);
    return status;
}

static void snapshot_fault(struct report *report, uint32_t status)
{
    report->status = status;
    if (status == CNPU_JOB_FAULT) {
        report->cause = reg_read(CNPU_GROUP_FAULT_CAUSE_OFFSET);
        report->member = reg_read(CNPU_GROUP_FAULT_MEMBER_ID_OFFSET);
        report->subprogram = reg_read(CNPU_GROUP_FAULT_SUBPROGRAM_ID_OFFSET);
        report->pc = reg_read(CNPU_GROUP_FAULT_PC_OFFSET);
    }
}

static int finish_group(struct report *report, uint32_t status)
{
    if (status == CNPU_JOB_BUSY) {
        reg_write(CNPU_GROUP_COMMAND_OFFSET, CNPU_GROUP_ABORT);
        io_fence();
        status = wait_for(CNPU_JOB_FAULT, CNPU_JOB_DONE, CLEANUP_TIMEOUT_CYCLES);
    }
    snapshot_fault(report, status);
    if (status == CNPU_JOB_DONE || status == CNPU_JOB_FAULT) {
        reg_write(CNPU_GROUP_COMMAND_OFFSET, CNPU_JOB_ACK);
        io_fence();
        status = wait_for(CNPU_JOB_IDLE, CNPU_JOB_IDLE, CLEANUP_TIMEOUT_CYCLES);
    }
    if (status != CNPU_JOB_IDLE) {
        if (report->error == SUCCESS)
            report->error = ACK_TIMEOUT;
        report->status = status;
        return CFOS_EXIT_DIRTY;
    }
    return (int)report->error;
}

static int run_group(const uint8_t *inputs, unsigned group, struct report *report)
{
    for (unsigned core = 0; core < MLP_CORE_COUNT; ++core) {
        const unsigned batch = group * MLP_CORE_COUNT + core;
        set_bus_base(&core_programs[core], 0,
                     (uintptr_t)(inputs + (size_t)batch * MLP_INPUT_BATCH_BYTES));
        for (size_t i = 0; i < sizeof(output[core]) / sizeof(output[core][0]); ++i)
            output[core][i] = 0x7e00; /* Missing DMA writes decode as NaN. */
    }

    io_fence();
    const uint64_t start = cycle();
    reg_write(CNPU_GROUP_COMMAND_OFFSET, CNPU_JOB_START);
    io_fence();
    const uint32_t status = wait_for(CNPU_JOB_DONE, CNPU_JOB_FAULT, GROUP_TIMEOUT_CYCLES);
    io_fence();
    report->group_cycles += cycle() - start;
    if (status != CNPU_JOB_DONE)
        report->error = status == CNPU_JOB_FAULT ? GROUP_FAULT : GROUP_TIMEOUT;
    return finish_group(report, status);
}

static void copy_group(uint16_t *logits, unsigned group, struct report *report)
{
    const unsigned first = group * MLP_GROUP_SAMPLES;
    for (unsigned row = 0; row < BATCH_SIZE; ++row) {
        for (unsigned core = 0; core < MLP_CORE_COUNT; ++core) {
            const unsigned sample = first + row * MLP_CORE_COUNT + core;
            if (sample >= MLP_SAMPLES)
                return;
            for (unsigned col = 0; col < MLP_CLASSES; ++col) {
                const unsigned offset = (col / TILE_COLS) * BATCH_SIZE * TILE_COLS
                                      + row * TILE_COLS + col % TILE_COLS;
                logits[(size_t)sample * MLP_CLASSES + col] = output[core][offset];
            }
            ++report->completed;
        }
    }
}

int cfos_entry(const struct cfos_args *args)
{
    if (args->rank != 0)
        return INVALID_ARGS;
    if (!args->output || args->output_size < sizeof(struct report))
        return INVALID_ARGS;
    struct report *report = args->output;
    *report = (struct report){
        .magic = {'C', 'N', 'P', 'U', 'M', 'L', 'P', '1'},
        .run_id = args->run_id, .samples = MLP_SAMPLES, .classes = MLP_CLASSES,
        .failed_group = NO_GROUP,
    };

    const unsigned groups = (MLP_SAMPLES + MLP_GROUP_SAMPLES - 1) / MLP_GROUP_SAMPLES;
    const uint64_t input_bytes = (uint64_t)groups * MLP_CORE_COUNT * MLP_INPUT_BATCH_BYTES;
    const uint64_t output_bytes = sizeof(*report) + (uint64_t)MLP_SAMPLES * MLP_CLASSES * 2;
    if (args->active_harts != 1 || !args->input || ((uintptr_t)args->input & 15) ||
        args->input_size != input_bytes || args->output_size != output_bytes) {
        report->error = INVALID_ARGS;
        return INVALID_ARGS;
    }
    cnpu_base = locate_cnpu(args->dtb);
    if (!cnpu_base) {
        report->error = UNSUPPORTED;
        return UNSUPPORTED;
    }

    report->error = configure_group();
    if (report->error != SUCCESS) {
        snapshot_fault(report, reg_read(CNPU_GROUP_STATUS_OFFSET));
        return report->error == NOT_IDLE ? CFOS_EXIT_DIRTY : (int)report->error;
    }

    const uint64_t start = cycle();
    for (unsigned group = 0; group < groups; ++group) {
        const int code = run_group(args->input, group, report);
        if (code != SUCCESS) {
            report->failed_group = group;
            report->elapsed_cycles = cycle() - start;
            return code;
        }
        copy_group((uint16_t *)(report + 1), group, report);
        ++report->groups;
    }
    report->elapsed_cycles = cycle() - start;
    return SUCCESS;
}
