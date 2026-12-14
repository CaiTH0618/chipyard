#ifndef CFOS_MAILBOX_H
#define CFOS_MAILBOX_H

#include "cfos.h"
#include "platform.h"
#include <stddef.h>

#define CFOS_CONSOLE_VERSION 1
#define CFOS_CONSOLE_OFFSET 4608

struct console {
    uint64_t version, run, config_pad[6];
    uint64_t seq, kind, count, request_pad[5];
    uint64_t ack, size, response_pad[6];
};

_Static_assert(sizeof(struct console) == 192, "console mailbox layout");
_Static_assert(CFOS_CONSOLE_OFFSET + sizeof(struct console) <= CFOS_STACK_BASE - CFOS_MAILBOX_ADDR,
               "console overlaps resident stacks");

#define CFOS_MAGIC UINT64_C(0x31534f4643594843)

enum { BOOTING, READY, BOOT_ERROR };
enum { BOOT_ABI = 1, BOOT_DTB, BOOT_HARTS };
enum { COMPLETED = 1, REJECTED };
enum { TRAP = 1, DIRTY };

struct boot_config {
    uint64_t magic, abi, layout, session, reserved[4];
};
struct boot_status {
    uint64_t session, online_mask, dtb, dtb_size, state, error, membw_base, membw_max;
};
struct command {
    uint64_t entry, stacks, stack_size, input, input_size, output, output_size, harts;
};
struct host_control {
    uint64_t staging, submitted, membw_rate, reserved[5];
};
struct runtime_control {
    uint64_t launch, done, outcome;
    uint64_t membw_cycles, membw_read_bytes, membw_write_bytes;
    uint64_t membw_read_limited, membw_write_limited;
};
struct hart_status {
    uint64_t online, done, fault;
    int64_t exit_code;
    uint64_t mcause, mepc, mtval, reserved;
};

struct mailbox {
    struct boot_config config;
    struct boot_status boot;
    struct command command;
    struct host_control host;
    struct runtime_control runtime;
    struct hart_status hart[CFOS_HART_LIMIT];
};

_Static_assert(offsetof(struct mailbox, hart) == 320, "mailbox header ABI");
_Static_assert(sizeof(struct hart_status) == 64, "hart ABI");
_Static_assert(sizeof(struct mailbox) <= CFOS_CONSOLE_OFFSET, "console overlaps mailbox");

#endif
