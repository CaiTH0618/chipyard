#ifndef CNPU_SERVE_SCHEDULER_H
#define CNPU_SERVE_SCHEDULER_H
#include <stdint.h>

struct serve_candidate {
    uint32_t id, op, session, cost, ready;
};

int serve_choose(const struct serve_candidate *requests, unsigned count, unsigned sjf, unsigned running);
#endif
