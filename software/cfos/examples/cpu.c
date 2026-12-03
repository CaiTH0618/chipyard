#include "cfos.h"

static uint64_t count[64];

int cfos_entry(const struct cfos_args *args)
{
    if (args->output_size < args->active_harts * 4 * sizeof(uint64_t))
        return 1;
    uint64_t *record = (uint64_t *)args->output + 4 * args->rank;
    record[0] = SIGNATURE;
    record[1] = args->hart_id;
    record[2] = ++count[args->rank];
    record[3] = args->input_size ? *(const uint8_t *)args->input : 0;
    return 0;
}
