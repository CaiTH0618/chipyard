#ifndef CNPU_SERVE_SCHEDULER_H
#define CNPU_SERVE_SCHEDULER_H
#include <stdint.h>

struct serve_candidate {
    uint32_t id, op, session, cost, ready;
};

int serve_choose(const struct serve_candidate *requests, unsigned count, unsigned sjf, unsigned running);
int serve_should_yield(unsigned policy, int resize, int ready_vision, int peer_can_run,
                       unsigned prior_yields, unsigned waiting_cost, unsigned running_cost);
#endif
