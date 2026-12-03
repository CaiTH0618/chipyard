#ifndef CFOS_H
#define CFOS_H

#define CFOS_ABI_VERSION 1
#define CFOS_APP_NOTE 0xcf01
#define CFOS_RUNTIME_NOTE 0xcf02

#ifndef __ASSEMBLER__
#include <stdint.h>

#define CFOS_EXIT_DIRTY INT32_MIN

struct cfos_args {
    uint64_t run_id;
    uint64_t hart_id, rank, active_harts, online_harts;
    const void *dtb;
    const void *input;
    uint64_t input_size;
    void *output;
    uint64_t output_size;
    uint64_t memory_base, memory_end; /* Entire experiment window, including this ELF and buffers. */
};

int cfos_entry(const struct cfos_args *args);
#endif
#endif
