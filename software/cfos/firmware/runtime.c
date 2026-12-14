#include <libfdt.h>
#include "mailbox.h"

static volatile struct mailbox *const mb = (void *)CFOS_MAILBOX_ADDR;

static volatile struct console *const console = (void *)(CFOS_MAILBOX_ADDR + CFOS_CONSOLE_OFFSET);

static uint64_t acquire(volatile const uint64_t *word)
{
    uint64_t value = *word;
    asm volatile("fence iorw, iorw" ::: "memory");
    return value;
}

static void publish(volatile uint64_t *word, uint64_t value)
{
    asm volatile("fence iorw, iorw" ::: "memory");
    *word = value;
}

static void pause_poll(void)
{
    for (unsigned i = 0; i < 32; ++i)
        asm volatile("nop");
}

static _Noreturn void park(void)
{
    for (;;)
        asm volatile("wfi");
}

static int string_prop(const void *value, int size, const char *expected)
{
    size_t needed = strlen(expected) + 1;
    return value && size == (int)needed && memcmp(value, expected, needed) == 0;
}

enum {
    MEMBW_ID = 0x00, MEMBW_MAX = 0x04, MEMBW_RATE = 0x08, MEMBW_FINISH = 0x0c,
    MEMBW_CYCLES = 0x10, MEMBW_READ = 0x18, MEMBW_WRITE = 0x20,
    MEMBW_READ_LIMITED = 0x28, MEMBW_WRITE_LIMITED = 0x30,
};

static volatile uint32_t *membw_reg(uintptr_t base, unsigned offset)
{
    return (volatile uint32_t *)(base + offset);
}

static void membw_discover(const void *dtb)
{
    int node = fdt_node_offset_by_compatible(dtb, -1, "chipyard,mem-bw-controller");
    if (node < 0)
        return;
    int parent = fdt_parent_offset(dtb, node);
    int address_cells = fdt_address_cells(dtb, parent);
    int size_cells = fdt_size_cells(dtb, parent);
    int len;
    const fdt32_t *reg = fdt_getprop(dtb, node, "reg", &len);
    if (!reg || address_cells < 1 || address_cells > 2 || size_cells < 1 || size_cells > 2 ||
        len != (address_cells + size_cells) * (int)sizeof(*reg))
        return;
    uintptr_t base = fdt32_to_cpu(reg[0]);
    if (address_cells == 2)
        base = (base << 32) | fdt32_to_cpu(reg[1]);
    uint64_t size = fdt32_to_cpu(reg[address_cells]);
    if (size_cells == 2)
        size = (size << 32) | fdt32_to_cpu(reg[address_cells + 1]);
    if (!base || base % 4096 || size != 4096 || *membw_reg(base, MEMBW_ID) != UINT32_C(0x4d425731))
        return;
    mb->boot.membw_base = base;
    mb->boot.membw_max = *membw_reg(base, MEMBW_MAX);
}

static int membw_start(uint64_t rate)
{
    uintptr_t base = mb->boot.membw_base;
    if (!base)
        return !rate;
    if (rate > mb->boot.membw_max)
        return 0;
    *membw_reg(base, MEMBW_RATE) = (uint32_t)rate;
    asm volatile("fence iorw, iorw" ::: "memory");
    return *membw_reg(base, MEMBW_RATE) == rate;
}

static uint64_t membw_counter(uintptr_t base, unsigned offset)
{
    uint64_t lo = *membw_reg(base, offset);
    return lo | ((uint64_t)*membw_reg(base, offset + 4) << 32);
}

static void membw_finish(int report)
{
    uintptr_t base = mb->boot.membw_base;
    if (!base)
        return;
    *membw_reg(base, MEMBW_FINISH) = 1;
    asm volatile("fence iorw, iorw" ::: "memory");
    if (report) {
        mb->runtime.membw_cycles = membw_counter(base, MEMBW_CYCLES);
        mb->runtime.membw_read_bytes = membw_counter(base, MEMBW_READ);
        mb->runtime.membw_write_bytes = membw_counter(base, MEMBW_WRITE);
        mb->runtime.membw_read_limited = membw_counter(base, MEMBW_READ_LIMITED);
        mb->runtime.membw_write_limited = membw_counter(base, MEMBW_WRITE_LIMITED);
    }
}

static uint64_t cpu_mask(const void *dtb)
{
    int cpus = fdt_path_offset(dtb, "/cpus");
    int cells = cpus < 0 ? 0 : fdt_address_cells(dtb, cpus);
    if (cells != 1 && cells != 2)
        return 0;

    uint64_t mask = 0;
    int node;
    fdt_for_each_subnode(node, dtb, cpus) {
        int len;
        const void *type = fdt_getprop(dtb, node, "device_type", &len);
        if (!string_prop(type, len, "cpu"))
            continue;
        const void *status = fdt_getprop(dtb, node, "status", &len);
        if (status ? !string_prop(status, len, "okay") : len != -FDT_ERR_NOTFOUND)
            continue;

        const fdt32_t *reg = fdt_getprop(dtb, node, "reg", &len);
        if (!reg || len != cells * (int)sizeof(*reg) || (cells == 2 && reg[0]))
            return 0;
        unsigned id = fdt32_to_cpu(reg[cells - 1]);
        if (id >= CFOS_HART_LIMIT || (mask & (UINT64_C(1) << id)))
            return 0;
        mask |= UINT64_C(1) << id;
    }
    /* The current BootROM wakes harts in consecutive CLINT slots starting at 0. */
    return node == -FDT_ERR_NOTFOUND && !(mask & (mask + 1)) ? mask : 0;
}

static _Noreturn void boot_error(uint64_t reason)
{
    mb->boot.error = reason;
    publish(&mb->boot.state, BOOT_ERROR);
    park();
}

static unsigned boot(const void *dtb)
{
    mb->boot.session = mb->config.session;
    if (mb->config.magic != CFOS_MAGIC || mb->config.abi != CFOS_ABI_VERSION ||
        mb->config.layout != CFOS_LAYOUT_ID || !mb->config.session)
        boot_error(BOOT_ABI);

    uintptr_t addr = (uintptr_t)dtb;
    if (addr < CFOS_DTB_BASE || addr > CFOS_DTB_END - sizeof(struct fdt_header) ||
        addr % 8 || fdt_check_header(dtb) ||
        fdt_totalsize(dtb) > CFOS_DTB_END - addr)
        boot_error(BOOT_DTB);

    uint64_t expected = cpu_mask(dtb);
    if (!expected)
        boot_error(BOOT_HARTS);

    mb->boot.dtb = addr;
    mb->boot.dtb_size = fdt_totalsize(dtb);
    membw_discover(dtb);
    publish(&mb->boot.online_mask, expected);
    unsigned count = 0;
    for (uint64_t bits = expected; bits; bits >>= 1)
        ++count;
    for (;;) {
        uint64_t seen = 0;
        for (unsigned i = 0; i < CFOS_HART_LIMIT; ++i)
            if (acquire(&mb->hart[i].online))
                seen |= UINT64_C(1) << i;
        if (seen & ~expected)
            boot_error(BOOT_HARTS);
        if (seen == expected)
            break;
        pause_poll();
    }
    console->run = 0;
    console->seq = 0;
    console->ack = 0;
    publish(&console->version, CFOS_CONSOLE_VERSION);
    publish(&mb->boot.state, READY);
    return count;
}

static int in_memory(uint64_t addr, uint64_t size)
{
    if (!size)
        return !addr;
    return addr >= CFOS_APP_BASE && addr < CFOS_APP_END && size <= CFOS_APP_END - addr;
}

/* The trap frame passes saved a0-a7. True returns directly from cfos_invoke. */
int cfos_syscall(unsigned hart, uint64_t regs[8])
{
    uint64_t op = regs[7], address = regs[0], count = regs[1];
    if (op == CFOS_SYS_EXIT)
        return 1;
    regs[0] = (uint64_t)-38; /* ENOSYS */
    if (op != CFOS_SYS_READ && op != CFOS_SYS_WRITE)
        return 0;
    uint64_t run = acquire(&console->run);
    if (hart || !run || run != mb->runtime.launch || mb->command.harts != 1)
        return 0;

    struct command c = mb->command;
    uint64_t cap = op == CFOS_SYS_READ ? c.input_size : c.output_size;
    uintptr_t buffer = op == CFOS_SYS_READ ? c.input : c.output;
    if (!count) {
        regs[0] = 0;
        return 0;
    }
    if (count > cap)
        count = cap;
    if (!count || !in_memory(address, count) || !in_memory(buffer, count)) {
        regs[0] = (uint64_t)-14; /* EFAULT */
        return 0;
    }
    if (op == CFOS_SYS_WRITE)
        memmove((void *)buffer, (void *)(uintptr_t)address, count);
    uint64_t seq = console->seq + 1;
    console->kind = op;
    console->count = count;
    publish(&console->seq, seq);
    while (acquire(&console->ack) != seq)
        pause_poll();

    uint64_t size = console->size;
    if (size > count || (op == CFOS_SYS_WRITE && !size)) {
        regs[0] = (uint64_t)-5; /* EIO */
        return 0;
    }
    if (op == CFOS_SYS_READ && size)
        memmove((void *)(uintptr_t)address, (void *)buffer, size);
    regs[0] = size;
    return 0;
}

static int overlaps(uint64_t a, uint64_t size_a, uint64_t b, uint64_t size_b)
{
    return size_a && size_b && a < b + size_b && b < a + size_a;
}

static int valid_command(struct command c, unsigned online)
{
    if (!c.harts || c.harts > online || !c.stack_size || c.stack_size % 16 ||
        c.stack_size > (CFOS_APP_END - CFOS_APP_BASE) / c.harts ||
        c.stacks % 16 || c.entry % 4)
        return 0;
    uint64_t stacks = c.stack_size * c.harts;
    return in_memory(c.entry, 4) && in_memory(c.stacks, stacks) &&
           in_memory(c.input, c.input_size) && in_memory(c.output, c.output_size) &&
           !overlaps(c.entry, 4, c.stacks, stacks) &&
           !overlaps(c.entry, 4, c.input, c.input_size) &&
           !overlaps(c.entry, 4, c.output, c.output_size) &&
           !overlaps(c.stacks, stacks, c.input, c.input_size) &&
           !overlaps(c.stacks, stacks, c.output, c.output_size) &&
           !overlaps(c.input, c.input_size, c.output, c.output_size);
}

extern int cfos_invoke(uint64_t entry, const struct cfos_args *args, uint64_t sp);

static void run(unsigned hart, unsigned online, uint64_t seq, struct command c)
{
    struct cfos_args args = {
        .run_id = seq, .hart_id = hart, .rank = hart,
        .active_harts = c.harts, .online_harts = online, .dtb = (const void *)mb->boot.dtb,
        .input = (const void *)c.input, .input_size = c.input_size,
        .output = (void *)c.output, .output_size = c.output_size,
        .memory_base = CFOS_APP_BASE, .memory_end = CFOS_APP_END,
    };
    volatile struct hart_status *status = &mb->hart[hart];
    int result = cfos_invoke(c.entry, &args, c.stacks + (hart + 1) * c.stack_size);
    status->exit_code = result;
    if (result == CFOS_EXIT_DIRTY) {
        if (hart == 0)
            membw_finish(0);
        publish(&status->fault, DIRTY);
        park();
    }
    publish(&status->done, seq);
}

static int faulted(void)
{
    for (unsigned i = 0; i < CFOS_HART_LIMIT; ++i)
        if (acquire(&mb->hart[i].fault))
            return 1;
    return 0;
}

static void lead(unsigned online)
{
    uint64_t done = 0;
    for (;;) {
        if (faulted())
            park();
        uint64_t seq = acquire(&mb->host.submitted);
        if (seq == done) {
            pause_poll();
            continue;
        }

        struct command command = mb->command;
        uint64_t outcome = REJECTED;
        if (seq > done && seq == mb->host.staging && valid_command(command, online) &&
            membw_start(mb->host.membw_rate)) {
            publish(&mb->runtime.launch, seq);
            run(0, online, seq, command);
            for (unsigned i = 1; i < online; ++i)
                while (acquire(&mb->hart[i].done) != seq) {
                    if (faulted()) {
                        membw_finish(0);
                        park();
                    }
                    pause_poll();
                }
            if (faulted()) {
                membw_finish(0);
                park();
            }
            membw_finish(1);
            outcome = COMPLETED;
        }
        mb->runtime.outcome = outcome;
        publish(&mb->runtime.done, seq);
        done = seq;
    }
}

void cfos_main(unsigned hart, const void *dtb)
{
    publish(&mb->hart[hart].online, 1);
    if (hart == 0) {
        lead(boot(dtb));
        return;
    }

    uint64_t state;
    while ((state = acquire(&mb->boot.state)) == BOOTING)
        pause_poll();
    uint64_t mask = mb->boot.online_mask;
    if (state != READY || !(mask & (UINT64_C(1) << hart)))
        park();

    unsigned online = 0;
    for (; mask; mask >>= 1)
        ++online;
    uint64_t last = 0;
    for (;;) {
        uint64_t seq = acquire(&mb->runtime.launch);
        if (seq != last) {
            struct command command = mb->command;
            if (hart < command.harts)
                run(hart, online, seq, command);
            else
                publish(&mb->hart[hart].done, seq);
            last = seq;
        }
        pause_poll();
    }
}

void cfos_trap(unsigned hart, uint64_t cause, uint64_t pc, uint64_t value)
{
    volatile struct hart_status *status = &mb->hart[hart];
    if (status->fault)
        park();
    status->mcause = cause;
    status->mepc = pc;
    status->mtval = value;
    publish(&status->fault, TRAP);
    if (hart == 0 && mb->boot.state == READY)
        membw_finish(0);
    park();
}
