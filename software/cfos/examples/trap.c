#include "cfos.h"

int cfos_entry(const struct cfos_args *args)
{
    if (args->rank == 0)
        asm volatile(".word 0");
    return 0;
}
