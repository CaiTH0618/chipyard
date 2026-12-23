// Isolated CFOS benchmark using exactly the service's launch and ACK path.
#include "experiment.c"

int cfos_entry(const struct cfos_args *args)
{
    struct report report = {0};
    int error = experiment_init(args, &report);
    if (error) return error;
    const uint64_t *header = args->input;
    uint64_t *out = args->output;
    if (args->input_size < 128 || header[0] != (uintptr_t)args->input ||
        header[1] > args->input_size || header[2] > args->input_size - header[1] ||
        args->output_size != header[2] + 32 || header[2] % 8) return BAD_INPUT;
    struct image cores[4];
    for (unsigned i = 0; i < 4; ++i) {
        uint64_t off = header[3 + 2*i], bytes = header[4 + 2*i];
        if (off > args->input_size || !bytes || bytes > args->input_size - off) return BAD_INPUT;
        cores[i] = (struct image){(uint8_t *)args->input + off, bytes};
    }
    if (!lease(0, 15, 0, 0, 0, 0)) return CONTEXT_REJECTED;
    for (unsigned i = 0; i < 4; ++i) {
        struct flight job = {.timing.mask = 15};
        error = launch(0, &job, cores, (struct image){0});
        if (error) break;
        while (!(read_reg(CNPU_CTX_TERMINAL_MASK_OFFSET) & 1)) {
            if (cycle() - job.submitted > segment_timeout) {
                write_reg(context(0) + CNPU_CTX_COMMAND, CNPU_CTX_ABORT);
                fence();
                uint64_t start = cycle();
                while (!(read_reg(CNPU_CTX_TERMINAL_MASK_OFFSET) & 1))
                    if (cycle() - start > cleanup_timeout) return CFOS_EXIT_DIRTY;
                job.aborting = 1;
                break;
            }
        }
        error = finish(0, &job, &report, cycle());
        if (error == CFOS_EXIT_DIRTY) return error;
        if (job.aborting) error = CONTEXT_TIMEOUT;
        if (error) break;
        out[i] = job.timing.device_cycles;
    }
    if (!lease(0, 0, 0, 0, 0, 0)) return CFOS_EXIT_DIRTY;
    if (error) return error;
    const volatile uint64_t *data = header + header[1]/8;
    for (unsigned i = 0; i < header[2]/8; ++i) out[4+i] = data[i];
    return 0;
}
