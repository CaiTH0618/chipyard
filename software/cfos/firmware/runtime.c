#include <libfdt.h>
#include "mailbox.h"

static volatile struct mailbox *const mb = (void *)CFOS_MAILBOX_ADDR;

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
    publish(&mb->boot.state, READY);
    return count;
}

static int in_memory(uint64_t addr, uint64_t size)
{
    if (!size)
        return !addr;
    return addr >= CFOS_APP_BASE && addr < CFOS_APP_END && size <= CFOS_APP_END - addr;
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
        if (seq > done && seq == mb->host.staging && valid_command(command, online)) {
            publish(&mb->runtime.launch, seq);
            run(0, online, seq, command);
            for (unsigned i = 1; i < online; ++i)
                while (acquire(&mb->hart[i].done) != seq) {
                    if (faulted())
                        park();
                    pause_poll();
                }
            if (faulted())
                park();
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
    status->mcause = cause;
    status->mepc = pc;
    status->mtval = value;
    publish(&status->fault, TRAP);
    park();
}
