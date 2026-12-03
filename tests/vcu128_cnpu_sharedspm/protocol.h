#ifndef CNPU_FPGA_PROTOCOL_H
#define CNPU_FPGA_PROTOCOL_H

#include <stdint.h>

#define FPGA_ABI_MAGIC UINT64_C(0x314d505355504e43) /* "CNPUSPM1" */
#define FPGA_ABI_VERSION 1
#define HART_COUNT 2
#define ROUND_COUNT 2
#define STRIPE 64u
#define CHUNK (2u * STRIPE)
#define TILE (2u * CHUNK)
#define GUARD STRIPE
#define INPUT_BYTES (ROUND_COUNT * TILE)
#define OUTPUT_STRIDE (2u * GUARD + ROUND_COUNT * TILE)

enum test_state { STATE_RUNNING = 1, STATE_PASS, STATE_FAIL, STATE_TRAP };
enum test_stage { STAGE_BOOT = 1, STAGE_CONFIG, STAGE_GROUP, STAGE_ACK, STAGE_VERIFY };
enum test_error { ERR_SYNC = 1, ERR_CONFIG, ERR_GROUP, ERR_ACK, ERR_OUTPUT };

struct mailbox {
    uint64_t state, hart, stage, error;
    uint64_t group_status, fault_cause, fault_member, fault_subprogram, fault_pc;
    uint64_t mcause, mepc, mtval;
    uint64_t offset, expected, actual, checked_bytes;
};

struct sync_area {
    uint64_t initialized, secondary_ready, group_result;
};

_Static_assert(sizeof(struct mailbox) == 128, "mailbox ABI");
_Static_assert(INPUT_BYTES == 512 && OUTPUT_STRIDE == 640, "linker buffer sizes");

extern volatile struct mailbox __mailboxes[HART_COUNT];
extern volatile struct sync_area __sync;
extern const uint8_t __input[INPUT_BYTES];
extern volatile uint8_t __outputs[HART_COUNT][OUTPUT_STRIDE];

#endif
