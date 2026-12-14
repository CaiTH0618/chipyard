/* QEMU substitutes only the CNPU device; the worker, CFOS and patching are real. */
#include "llama_session.h"
#include "assets.h"

int llama_start(uint64_t *shared)
{
    *shared = SHARED_BASE;
    return 0;
}

int llama_lease(unsigned mask, unsigned events)
{
    (void)mask;
    (void)events;
    return 0;
}

void llama_fence(void) {}

uint64_t llama_cycle(void)
{
    return 0;
}

uint32_t llama_greedy(const uint16_t *logits)
{
    (void)logits;
    return 578;
}

int llama_segment(const struct llama_assets *assets, const struct llama_segment *segment,
                  const uint64_t values[SYMBOLS], unsigned token)
{
    if (!token)
        return 1;
    for (unsigned core = 0; core < 4; ++core) {
        struct image image;
        if (llama_bind(assets, segment, values, core, &image))
            return 2;
    }
    return 0;
}
