#ifndef CNPU_MEMBW_BENCH_H
#define CNPU_MEMBW_BENCH_H

struct cfos_args;
unsigned membw_bench_prepare(unsigned id);
int membw_bench(const struct cfos_args *args, unsigned bytes, void *output, unsigned capacity);
unsigned membw_bench_report_bytes(void);

#endif
