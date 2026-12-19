// Kernels for tests/gpu/chain_live_test.cpp: a latency-bound dependent
// chain (the C1 case of benchmarks/cuda/access_cost_bench). The 32 lanes of a
// warp follow one chain of 'hops' 4-byte loads, each from its own 4 KiB page,
// at an offset taken from the previous load, so every load waits for the one
// before it. Pages ((warp * 128 + k) * 7919) mod 16384 are distinct for
// k < 16384 (7919 is odd).
#include <cstdint>

extern "C" __global__ void chain_c1(const std::uint32_t* data, unsigned hops, std::uint32_t* out)
{
    const std::uint32_t thread = blockIdx.x * blockDim.x + threadIdx.x;
    const std::uint32_t warp = thread >> 5;
    std::uint32_t value = 0, sum = 0;
    for (std::uint32_t k = 0; k < hops; ++k) {
        const std::uint32_t page = ((warp * 128U + k) * 7919U) & 16383U;
        value = data[page * 1024U + (value & 1023U)];
        sum += value ^ k;
    }
    out[thread] = sum;
}
