// One-thread kernel behind the host entry hbfsim_prefetch_async
// (include/hbfsim/prefetch.h). The launch gate compiles this file to PTX at
// build time, embeds it, loads it once per CUDA context and binds the module's
// __hbfsim_control / __hbfsim_control_generation like any instrumented module.
// The whole device helper is included so that the module carries its own copy
// of __hbfsim_arch_prefetch_v1 and of the control globals; code the kernel
// does not reach is dropped by the whole-program compile.
#include "hbf_device.cu"

extern "C" __global__ void __hbfsim_prefetch_kernel_v1(std::uint64_t address,
                                                       std::uint64_t bytes)
{
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        (void)__hbfsim_arch_prefetch_v1(address, bytes);
    }
}

// Stream-ordered origin for opt-in serial memory service. Use the same
// generation-checked binding as the other internal kernels.
extern "C" __global__ void __hbfsim_serial_clock_v1()
{
    const auto start = gpu_time_ns();
    const auto control = module_constant(&__hbfsim_control);
    const auto generation = module_constant(&__hbfsim_control_generation);
    if (!control || !generation) return;
    auto* state = settle_timing_state(control, generation);
    auto* area = state ? settle_area_of(state, generation) : nullptr;
    if (!area) return;
    area->totals.serial_start_ns = start;
    area->totals.serial_grid = grid_epoch();
}
