#ifndef CNPU_SERVE_LLAMA_ATTENTION_H
#define CNPU_SERVE_LLAMA_ATTENTION_H

#include "runtime.h"
#include "cnpu_contract.h"

int llama_attention_prepare(unsigned prefix, unsigned rows, uintptr_t lut, struct image core[4]);
void llama_attention_bind(uintptr_t work, const uint32_t offsets[4]);

#if CNPU_SHAPED_MXU
enum { LLAMA_PACKED_K_BYTES = 1024 * 1024 };
void llama_attention_bind_cached(uintptr_t work, const uint32_t offsets[4],
                                 void *k_panels, unsigned *packed_through);
#endif

#endif
