#ifndef CNPU_SERVE_LLAMA_H
#define CNPU_SERVE_LLAMA_H

#include <stdint.h>

int serve_llama_start(unsigned session, const uint32_t *tokens, unsigned count);
/* Boundary 0 denotes a completed window; otherwise it is the next subgraph index. */
int serve_llama_step(uint32_t *output, uint32_t *bytes, unsigned *boundary);
int serve_llama_rewind(unsigned session, unsigned prefix);

int serve_llama_test(const uint32_t *packet, unsigned words, uint8_t *output,
                     unsigned capacity, unsigned *bytes);

#endif
