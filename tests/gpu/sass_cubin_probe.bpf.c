#define SEC(name) __attribute__((section(name), used))

// Attach point for the kernel of tests/gpu/sass_cubin_only_live_test: the
// HBF pass rewrites kernels named by an attach point.
SEC("kprobe/hbfsim_cubin_copy")
int cuda__sass_cubin_copy(void* context)
{
    (void)context;
    return 0;
}

char LICENSE[] SEC("license") = "GPL";
