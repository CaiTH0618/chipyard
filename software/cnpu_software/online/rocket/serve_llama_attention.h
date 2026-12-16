#ifndef CNPU_SERVE_LLAMA_ATTENTION_H
#define CNPU_SERVE_LLAMA_ATTENTION_H

#include "runtime.h"

int llama_attention_prepare(unsigned prefix, unsigned rows, uintptr_t lut, struct image core[4]);
void llama_attention_bind(uintptr_t work, const uint32_t offsets[4]);

#endif
