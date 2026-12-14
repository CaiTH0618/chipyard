/* Test coherent HBM exchange during one ordinary CFOS experiment. */
#include "cfos.h"

enum { ROUNDS = 4 };
#define READY_XOR UINT64_C(0x65ac02d1bcf49e37)
#define REPLY_XOR UINT64_C(0xf6492cad1765be80)

static void fence(void)
{
    __asm__ volatile ("fence iorw, iorw" ::: "memory");
}

static uint64_t cycle(void)
{
    uint64_t now;
    __asm__ volatile ("rdcycle %0" : "=r"(now));
    return now;
}

int cfos_entry(const struct cfos_args *args)
{
    if (args->rank || args->active_harts != 1 || !args->input || !args->output
            || args->input_size != 128 || args->output_size != 128)
        return 1;
    const volatile uint64_t *request = args->input;
    volatile uint64_t *response = args->output;
    uint64_t nonce = request[0];
    response[0] = nonce ^ READY_XOR;
    fence();

    for (uint64_t seq = 1; seq <= ROUNDS; ++seq) {
        uint64_t start = cycle();
        while (request[8] != seq) {
            if (cycle() - start > UINT64_C(2000000000))
                return 2;
        }
        fence();
        uint64_t payload = request[1];
        if (request[2] != (payload ^ nonce ^ seq))
            return 3;
        response[1] = payload ^ nonce ^ REPLY_XOR;
        response[2] = ~payload;
        fence();
        response[8] = seq;
        fence();
    }
    return 0;
}
