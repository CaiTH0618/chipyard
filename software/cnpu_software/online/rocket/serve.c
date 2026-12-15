#include "cfos.h"
#include "experiment.h"
#include "membw.h"
#include "assets.h"
#include "serve_wire.h"
#include "serve_llama.h"

_Alignas(64) static uint8_t input[INPUT_BYTES], output[OUTPUT_BYTES];

struct test_bw {
    uint32_t rate, restored, profile, restored_profile;
    struct membw_stats stats;
};
_Static_assert(sizeof(struct pair_stats) == 32, "pair statistics wire layout");
_Static_assert(sizeof(struct test_bw) == 56, "test bandwidth wire layout");

static int transfer(void *buffer, uint64_t bytes, int write)
{
    uint8_t *cursor = buffer;
    while (bytes) {
        long count = write ? cfos_write(cursor, bytes) : cfos_read(cursor, bytes);
        if (count <= 0)
            return -1;
        cursor += count;
        bytes -= count;
    }
    return 0;
}

int cfos_entry(const struct cfos_args *args)
{
    if (args->rank || args->active_harts != 1)
        return 1;
    struct report startup = {0};
    int error = experiment_init(args, &startup);
    if (error)
        return error;
    for (unsigned i = 1; i < PROFILE_COUNT; ++i) {
        error = experiment_select(i);
        if (error || (error = experiment_prepare(&startup)))
            return error;
    }
    error = experiment_select(0);
    if (error)
        return error;
    struct membw device = membw_discover(args->dtb);
    uint32_t state[] = {membw_rate(device), 0, 0};
    uint32_t caps[] = {device.base != 0, device.max, state[0], PROFILE_COUNT};
    struct serve_message reply = { .magic = SERVE_MAGIC, .bytes = sizeof(caps) };
    if (transfer(&reply, sizeof(reply), 1) || transfer(caps, sizeof(caps), 1))
        return 1;
    struct cfos_args io = *args;
    io.output = output;
    const unsigned sizes[] = SERVE_INPUT_SIZES;
    uint32_t last_id = 0;
    for (;;) {
        struct serve_message command;
        if (transfer(&command, sizeof(command), 0))
            return 1;
        if (command.magic != SERVE_MAGIC || command.id <= last_id)
            return 1;
        last_id = command.id;
        reply = (struct serve_message){SERVE_MAGIC, command.op, command.id, 0, 0};
        struct test_bw measurement = {0};
        struct pair_stats pair = {0};
        struct serve_llama_reply llm = {0};
        uint32_t profile = state[2];
        if ((command.op == SERVE_SET_BW || command.op == SERVE_TEST)
                && command.bytes == sizeof(profile)) {
            if (transfer(&profile, sizeof(profile), 0))
                return 1;
            if (profile == SERVE_INHERIT)
                profile = state[2];
        }
        uint32_t rate = command.value == SERVE_INHERIT ? state[0] : command.value;
        if (command.op == SERVE_SET_BW && command.bytes == sizeof(profile)) {
            error = 0;
            if (profile >= PROFILE_COUNT
                    || (command.value != SERVE_INHERIT && (!device.base || rate > device.max)))
                error = 9;
            else if (command.value != SERVE_INHERIT && !membw_set(device, rate)) {
                if (!membw_set(device, state[0]))
                    return CFOS_EXIT_DIRTY;
                error = 9;
            } else {
                error = experiment_select(profile);
                if (error)
                    return error;
                state[0] = membw_rate(device);
                ++state[1];
                state[2] = profile;
                reply.bytes = sizeof(state);
            }
        } else if (command.op == SERVE_INFER && command.value < MODEL_COUNT
                && command.bytes == sizes[command.value]) {
            unsigned model = command.value;
            if (transfer(input + profiles[state[2]].models[model].input, command.bytes, 0))
                return 1;
            io.input = input;
            error = experiment_infer(&io, model);
            reply.bytes = error ? 0 : profiles[state[2]].models[model].logits_bytes;
        } else if (command.op == SERVE_PAIR && !command.value && command.bytes == sizes[0] + sizes[1]) {
            const struct experiment_assets *assets = &profiles[state[2]];
            for (unsigned i = 0; i < 2; ++i)
                if (transfer(input + assets->models[i].input, sizes[i], 0))
                    return 1;
            io.input = input;
            error = experiment_pair(&io, &pair);
            reply.bytes = error ? 0 : sizeof(pair) + assets->models[0].logits_bytes + assets->models[1].logits_bytes;
        } else if (command.op == SERVE_TEST && command.bytes == sizeof(profile)) {

            struct report *report = io.output;
            *report = startup;
            report->magic = REPORT_MAGIC;
            report->run_id = args->run_id;
            report->failed_case = NONE;
            if (profile >= PROFILE_COUNT
                    || (command.value != SERVE_INHERIT && (!device.base || rate > device.max)))
                error = 9;
            else if (!membw_set(device, rate)) {
                if (!membw_set(device, state[0]))
                    return CFOS_EXIT_DIRTY;
                error = 9;
            } else {
                error = experiment_select(profile);
                if (error)
                    return error;
                io.input = profiles[profile].test_input;
                measurement.profile = profile;
                measurement.rate = membw_rate(device);
                error = experiment_run(&io);
                if (error == CFOS_EXIT_DIRTY)
                    return error;
                measurement.stats = membw_finish(device);
                if (!membw_set(device, state[0]))
                    return CFOS_EXIT_DIRTY;
                measurement.restored = membw_rate(device);
                if (experiment_select(state[2]))
                    return CFOS_EXIT_DIRTY;
                measurement.restored_profile = state[2];
                reply.bytes = error ? 0 : sizeof(measurement) + profiles[profile].output_bytes;
            }
#if SERVE_HAS_LLAMA
        } else if (command.op == SERVE_LLAMA) {
            struct serve_llama_request request;
            if (command.bytes < sizeof(request) || transfer(&request, sizeof(request), 0)
                    || !request.rows || request.rows > 32
                    || command.bytes != sizeof(request) + request.rows * 4096
                    || transfer(serve_llama_input(), request.rows * 4096, 0))
                return 1;
            error = state[2] ? 10 : serve_llama_window(command.value, &request, &llm);
            reply.bytes = error ? 0 : sizeof(llm);
        } else if (command.op == SERVE_REWIND && command.bytes == sizeof(uint32_t)) {
            uint32_t prefix;
            if (transfer(&prefix, sizeof(prefix), 0))
                return 1;
            error = serve_llama_rewind(command.value, prefix);
#endif
        } else if (command.op == SERVE_STOP && !command.bytes) {
            return transfer(&reply, sizeof(reply), 1) ? 1 : 0;
        } else {
            return 1;
        }
        if (error == CFOS_EXIT_DIRTY)
            return error;
        reply.value = error;
        if (transfer(&reply, sizeof(reply), 1))
            return 1;
        if (error || !reply.bytes)
            continue;
        if (command.op == SERVE_TEST) {
            if (transfer(&measurement, sizeof(measurement), 1) || transfer(output, profiles[profile].output_bytes, 1))
                return 1;
        } else if (command.op == SERVE_PAIR) {
            const struct experiment_assets *assets = &profiles[state[2]];
            const struct scenario *scenario = &assets->scenarios[assets->pair_case];
            if (transfer(&pair, sizeof(pair), 1))
                return 1;
            for (unsigned i = 0; i < 2; ++i)
                if (transfer(output + scenario->output[i], assets->models[i].logits_bytes, 1))
                    return 1;
        } else if (transfer(command.op == SERVE_SET_BW ? (void *)state :
                            command.op == SERVE_LLAMA ? (void *)&llm : output, reply.bytes, 1))
            return 1;
    }
}
