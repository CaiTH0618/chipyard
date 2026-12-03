#include "cfos.h"
#include "cnpu_mmio.h"
#include "resnet50_abi.h"

#include <libfdt.h>
#include <stddef.h>
#include <stdbool.h>
#include <string.h>

#define CORE_COUNT 2u
#define CLEANUP_TIMEOUT_CYCLES 20000000u

enum failure { SUCCESS, INVALID_ARGS, UNSUPPORTED, NOT_IDLE, GROUP_FAULT, GROUP_TIMEOUT, ACK_TIMEOUT };
enum region { WEIGHTS, ZERO, INPUT, OUTPUT, WORK };

struct operation {
    uint32_t offset, bytes, relocation, relocations, tensor_offset, tensor_bytes;
};

#include "assets.h"

#define HEADER_BYTES ((sizeof(struct report) + sizeof(uint64_t) * OP_COUNT + 15u) & ~(size_t)15u)
#define ADDRESS_MASK ((UINT64_C(1) << 56) - 1)

extern const uint8_t weights[], templates[];
extern const uint32_t relocations[];

_Alignas(64) static const uint8_t zero_source[128u * 1024u];
_Alignas(64) static uint8_t images[CORE_COUNT][PROGRAM_BYTES];
_Alignas(64) static uint8_t workspace[CORE_COUNT][WORK_BYTES];
static uintptr_t cnpu_base;

#ifndef REPORT_MAGIC
#define REPORT_MAGIC "CNPUR501"
#endif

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
    const uint64_t required = cnpu_core_offset(CORE_COUNT - 1) + CNPU_FAULT_PC_OFFSET + 4;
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

static void relocate(unsigned core, const struct operation *op, bool external,
                     const uint8_t *input, const uint8_t *output)
{
    const uintptr_t base[] = {
        (uintptr_t)weights, (uintptr_t)zero_source, (uintptr_t)input,
        (uintptr_t)output, (uintptr_t)workspace[core],
    };
    for (size_t i = 0; i < op->relocations; ++i) {
        const size_t offset = op->offset + relocations[op->relocation + i];
        uint64_t token;
        memcpy(&token, templates + offset, sizeof(token));
        const unsigned region = token >> 56;
        if (external != (region == INPUT || region == OUTPUT))
            continue;
        const uint64_t address = base[region] + (token & ADDRESS_MASK);
        memcpy(images[core] + offset, &address, sizeof(address));
    }
}

static int run_group(const struct operation *op, unsigned count, struct report *report,
                     uint64_t *operation_cycles)
{
    for (unsigned core = 0; core < count; ++core) {
        const uint64_t address = (uintptr_t)(images[core] + op->offset);
        const uintptr_t base = cnpu_core_offset(core);
        reg_write(base + CNPU_JOB_BASE_LO_OFFSET, (uint32_t)address);
        reg_write(base + CNPU_JOB_BASE_HI_OFFSET, (uint32_t)(address >> 32));
        reg_write(base + CNPU_JOB_BYTES_OFFSET, op->bytes);
    }

    reg_write(CNPU_GROUP_CORE_MASK_OFFSET(0), (1u << count) - 1u);
    io_fence();
    const uint64_t start = cycle();
    reg_write(CNPU_GROUP_COMMAND_OFFSET, CNPU_JOB_START);
    io_fence();
    const uint32_t status = wait_for(CNPU_JOB_DONE, CNPU_JOB_FAULT, GROUP_TIMEOUT_CYCLES);
    io_fence();
    const uint64_t duration = cycle() - start;
    *operation_cycles += duration;
    report->group_cycles += duration;
    if (status != CNPU_JOB_DONE)
        report->error = status == CNPU_JOB_FAULT ? GROUP_FAULT : GROUP_TIMEOUT;
    return finish_group(report, status);
}

int cfos_entry(const struct cfos_args *args)
{
    if (args->rank || args->active_harts != 1 || !args->output ||
        ((uintptr_t)args->output & 15) || args->output_size < HEADER_BYTES)
        return INVALID_ARGS;
    struct report *report = args->output;
    *report = (struct report){
        .magic = REPORT_MAGIC, .run_id = args->run_id,
        .failed_sample = UINT32_MAX, .failed_operation = UINT32_MAX,
    };

    struct request request = {0};
    if (args->input && args->input_size >= sizeof(request) && !((uintptr_t)args->input & 15))
        memcpy(&request, args->input, sizeof(request));
    report->samples = request.samples;
    report->debug = request.debug;
    if (memcmp(request.magic, "CNPUIN01", 8) || !request.samples ||
        request.samples > DATASET_SAMPLES || request.debug > 1 ||
        (request.debug && request.samples != 1) ||
        args->input_size != sizeof(request) + (uint64_t)request.samples * INPUT_BYTES ||
        args->output_size != HEADER_BYTES + (uint64_t)request.samples * LOGITS_BYTES +
                             (request.debug ? DEBUG_BYTES : 0u)) {
        report->error = INVALID_ARGS;
        return INVALID_ARGS;
    }
    cnpu_base = locate_cnpu(args->dtb);
    if (!cnpu_base || reg_read(CNPU_VERSION_OFFSET) != CNPU_MMIO_SHARED_VERSION ||
        reg_read(CNPU_CORE_COUNT_OFFSET) < CORE_COUNT) {
        report->error = UNSUPPORTED;
        return UNSUPPORTED;
    }
    if (reg_read(CNPU_GROUP_STATUS_OFFSET) != CNPU_JOB_IDLE ||
        reg_read(cnpu_core_offset(0) + CNPU_JOB_STATUS_OFFSET) != CNPU_JOB_IDLE ||
        reg_read(cnpu_core_offset(1) + CNPU_JOB_STATUS_OFFSET) != CNPU_JOB_IDLE) {
        report->error = NOT_IDLE;
        return CFOS_EXIT_DIRTY;
    }
    for (unsigned w = 1; w < 16; ++w)
        reg_write(CNPU_GROUP_CORE_MASK_OFFSET(w), 0);
    reg_write(CNPU_GROUP_FLAGS_OFFSET, 0);

    const uint64_t start = cycle();
    for (unsigned core = 0; core < CORE_COUNT && core < request.samples; ++core) {
        memcpy(images[core], templates, PROGRAM_BYTES);
        for (unsigned i = 0; i < OP_COUNT; ++i)
            relocate(core, &operations[i], false, NULL, NULL);
    }
    uint64_t *times = (uint64_t *)(report + 1);
    for (unsigned i = 0; i < OP_COUNT; ++i)
        times[i] = 0;
    uint8_t *logits = (uint8_t *)report + HEADER_BYTES;
    uint8_t *debug = logits + (size_t)request.samples * LOGITS_BYTES;
    const uint8_t *inputs = (const uint8_t *)args->input + sizeof(request);
    for (unsigned sample = 0; sample < request.samples; sample += CORE_COUNT) {
        const unsigned count = request.samples - sample < CORE_COUNT ? 1 : CORE_COUNT;
        for (unsigned core = 0; core < count; ++core) {
            const uint8_t *input = inputs + (size_t)(sample + core) * INPUT_BYTES;
            uint8_t *out = logits + (size_t)(sample + core) * LOGITS_BYTES;
            for (size_t col = 0; col < LOGITS_BYTES / 2; ++col)
                ((uint16_t *)out)[col] = 0x7e00;
#ifdef EXTERNAL_OP_COUNT
            for (unsigned i = 0; i < EXTERNAL_OP_COUNT; ++i)
                relocate(core, &operations[external_operations[i]], true, input, out);
#else
            relocate(core, &operations[0], true, input, out);
            relocate(core, &operations[OP_COUNT - 1], true, input, out);
#endif
        }
        for (unsigned i = 0; i < OP_COUNT; ++i) {
            const struct operation *op = &operations[i];
            const int status = run_group(op, count, report, &times[i]);
            if (status != SUCCESS) {
                report->failed_sample = sample;
                report->failed_operation = i;
                report->elapsed_cycles = cycle() - start;
                return status;
            }
            ++report->groups;
            if (request.debug && op->tensor_bytes) {
                memcpy(debug, workspace[0] + op->tensor_offset, op->tensor_bytes);
                debug += op->tensor_bytes;
            }
        }
        report->completed += count;
    }
    report->elapsed_cycles = cycle() - start;
    return SUCCESS;
}
