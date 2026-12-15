#include "serve_scheduler.h"
#include "serve_wire.h"

int serve_choose(const struct serve_candidate *requests, unsigned count, unsigned sjf, unsigned running)
{
    uint32_t boundary = UINT32_MAX, best_id = UINT32_MAX, best_cost = UINT32_MAX;
    int barrier = -1, best = -1;
    unsigned earlier = 0;
    for (unsigned i = 0; i < count; ++i) {
        const struct serve_candidate *r = &requests[i];
        if (r->id && r->op != SERVE_INFER && r->op != SERVE_CHAT && r->id < boundary) {
            boundary = r->id;
            barrier = i;
        }
    }
    for (unsigned i = 0; i < count; ++i) {
        const struct serve_candidate *r = &requests[i];
        if (!r->id || r->id >= boundary)
            continue;
        earlier = 1;
        if (sjf && !r->ready)
            continue;
        if (sjf && r->op == SERVE_CHAT) {
            unsigned prior = 0;
            for (unsigned j = 0; j < count; ++j)
                prior |= requests[j].id && requests[j].id < r->id
                         && requests[j].op == SERVE_CHAT && requests[j].session == r->session;
            if (prior)
                continue;
        }
        uint32_t cost = sjf ? r->cost : 0;
        if (cost < best_cost || (cost == best_cost && r->id < best_id)) {
            best_id = r->id;
            best_cost = cost;
            best = i;
        }
    }
    return !earlier && !running ? barrier : best;
}
