// Kernels for the access-cost micro-benchmark (benchmarks/cuda/access_cost_bench.cu).
//
// One kernel, two address layouts, so that a single bpftime probe section
// covers every case and every case runs the same rewritten code:
//   layout 0 (K1/K3/K4/K6): all 32 lanes of a warp read the same 16 KiB page;
//                         lane l reads word k * 32 + l of the warp's page.
//   layout 1 (K2/K5):    the 32 lanes of a warp read 32 different pages.
// Each lane performs kIterations 4-byte loads, so one launch of kWarps warps
// touches kWarps * 32 * kIterations * 4 bytes = 64 MiB exactly once.
// K3/K6 pass a pointer to a buffer that is not registered with HBFSim; K4-K6
// are K1-K3 launched while request accounting is off. Both are host-side
// choices.

#include <cstdint>

#include "access_cost_shape.hpp"

extern "C" __global__ void hbf_access_cost_kernel(
    const std::uint32_t* data, std::uint32_t layout, std::uint32_t* warp_sums)
{
    using namespace hbfsim::bench;
    const std::uint32_t lane = threadIdx.x & 31U;
    const std::uint32_t thread =
        blockIdx.x * blockDim.x + threadIdx.x;
    const std::uint32_t warp = thread >> 5U;
    std::uint32_t sum = 0;
    for (std::uint32_t k = 0; k < kIterations; ++k) {
        const std::uint32_t word = access_cost_word(layout, thread, k);
        sum += data[word] ^ k;
    }
    for (unsigned offset = 16; offset > 0; offset >>= 1U) {
        sum += __shfl_down_sync(0xffffffffU, sum, offset);
    }
    if (lane == 0) {
        warp_sums[warp] = sum;
    }
}
