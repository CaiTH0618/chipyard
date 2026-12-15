#ifndef CNPU_SERVE_LLAMA_H
#define CNPU_SERVE_LLAMA_H

#include <stdint.h>

struct serve_llama_request {
    uint32_t prefix, rows, score;
};

struct serve_llama_reply {
    uint32_t prefix, token;
};

void *serve_llama_input(void);
int serve_llama_window(unsigned session, const struct serve_llama_request *request,
                       struct serve_llama_reply *reply);
int serve_llama_rewind(unsigned session, unsigned prefix);

#endif
