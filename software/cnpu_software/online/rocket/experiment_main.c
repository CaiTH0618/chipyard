#include "cfos.h"
#include "experiment.h"
#include "assets.h"

int cfos_entry(const struct cfos_args *args)
{
    if (args->rank || args->active_harts != 1 || !args->input || !args->output
            || args->input_size != INPUT_BYTES || args->output_size != OUTPUT_BYTES
            || ((uintptr_t)args->input | (uintptr_t)args->output) & 31)
        return 1;

    struct report *report = args->output;
    *report = (struct report){.magic = REPORT_MAGIC, .run_id = args->run_id, .failed_case = NONE};
    int error = experiment_init(args, report);
    return error ? error : experiment_run(args);
}
