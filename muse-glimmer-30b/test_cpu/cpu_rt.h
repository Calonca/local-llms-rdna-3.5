/* The table of kernels that kernels_to_cpu.py writes */
#pragma once

typedef struct {
    const char *name;
    void      (*call)(const char *args);
    int         arg_bytes;
} cpu_kernel;

extern const cpu_kernel cpu_kernels[];
extern const int cpu_n_kernels;
