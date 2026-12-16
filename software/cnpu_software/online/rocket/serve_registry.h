#ifndef CNPU_SERVE_REGISTRY_H
#define CNPU_SERVE_REGISTRY_H

#include "experiment.h"
#include <stddef.h>

#define PROFILE_CAPACITY 8
#define VISION_CAPACITY 16
#define LLAMA_WINDOW_COUNT 32
#define LLAMA_LAYER_COUNT 16

struct asset_span { uint64_t offset, bytes; };
struct profile_record {
    struct asset_span spans[8];
    uint32_t binding_count, config_count, segment_count, private_bytes, shared_bytes;
    uint32_t configs[VISION_CAPACITY];
};
struct model_record { uint32_t input_bytes, cost, profile_mask, reserved; };
struct resident_window {
    uint32_t segments, bindings, groups, relocation_bytes, program_bytes,
             constant_bytes, tables, relocations, programs, constants;
};
struct llama_record {
    struct asset_span windows, weights, embedding;
    uint32_t profiles, cost, eos, rope, lut, shared_bytes;
    uint64_t weight_bytes;
    struct resident_window rows[LLAMA_WINDOW_COUNT];
    uint32_t attention[LLAMA_LAYER_COUNT][4];
};
struct registry_plan {
    uint64_t target, bytes;
    uint32_t profile_count, vision_count;
    struct model_record entries[VISION_CAPACITY];
    struct profile_record profiles[PROFILE_CAPACITY];
    struct llama_record llama;
    struct asset_span membw;
};
extern struct registry_plan registry;
extern struct experiment_assets profiles[PROFILE_CAPACITY];
extern const uint8_t *asset_base;
int registry_boot(const struct cfos_args *args);
unsigned registry_missing(unsigned profile);
int registry_vision(unsigned model, unsigned profile);

#endif
