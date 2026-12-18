#define SEC(name) __attribute__((section(name), used))

// Attach point for benchmarks/cuda/access_cost_kernels.cu; the probe body is
// empty because the benchmark measures the rewritten accesses, not the probe.
SEC("kprobe/hbf_access_cost_kernel")
int cuda__hbf_access_cost(void* context)
{
    (void)context;
    return 0;
}

char LICENSE[] SEC("license") = "GPL";
