// Plain kernels for tests/gpu/settle_live_test.cpp. Compiled to PTX without
// the device helper; the test runs them natively and after the PTX pass in
// FAST settle mode. A page is 4 KiB = 256 uint4; every lane reads one uint4.
#include <cstdint>

// Warp w reads pages w*k .. w*k+k-1 in order: k first touches per warp.
extern "C" __global__ void settle_chain(const uint4* __restrict__ data,
                                        unsigned k, unsigned* out)
{
    const unsigned thread = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned warp = thread / 32;
    const unsigned lane = threadIdx.x % 32;
    unsigned sum = 0;
    for (unsigned i = 0; i < k; ++i) {
        const auto page = static_cast<std::uint64_t>(warp) * k + i;
        const uint4 v = data[page * 256 + lane * 8];
        sum = sum * 31 + (v.x ^ v.y ^ v.z ^ v.w);
    }
    out[thread] = sum;
}

// 32 consecutive warps share one page.
extern "C" __global__ void settle_shared(const uint4* __restrict__ data,
                                         unsigned* out)
{
    const unsigned thread = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned warp = thread / 32;
    const unsigned lane = threadIdx.x % 32;
    const auto page = static_cast<std::uint64_t>(warp / 32);
    const uint4 v = data[page * 256 + (warp % 32) * 8 + lane % 8];
    out[thread] = v.x + v.y * 3 + v.z * 5 + v.w * 7;
}
// Warp w reads page w only; launched with more blocks than the GPU holds at
// once, so later waves of blocks touch their pages after earlier waves end.
extern "C" __global__ void settle_waves(const uint4* __restrict__ data,
                                        unsigned* out)
{
    const unsigned thread = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned warp = thread / 32;
    const unsigned lane = threadIdx.x % 32;
    const uint4 v = data[static_cast<std::uint64_t>(warp) * 256 + lane * 8];
    out[thread] = v.x ^ (v.y << 1) ^ (v.z << 2) ^ (v.w << 3);
}
// Warp w reads page w only, through 40 loads whose values stay live until
// the end, so the kernel needs many registers and registers, not threads,
// limit its blocks per SM.
extern "C" __global__ void settle_waves_regs(const uint4* __restrict__ data,
                                             unsigned* out)
{
    const unsigned thread = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned warp = thread / 32;
    const unsigned lane = threadIdx.x % 32;
    const uint4* page = data + static_cast<std::uint64_t>(warp) * 256;
    uint4 v[40];
#pragma unroll
    for (unsigned i = 0; i < 40; ++i) v[i] = page[(lane * 8 + i * 7) % 256];
    unsigned sum = 0;
#pragma unroll
    for (unsigned i = 0; i < 40; ++i)
        sum = sum * 33 + (v[i].x ^ (v[i].y * 3) ^ (v[i].z * 5) ^ (v[i].w * 7));
    out[thread] = sum;
}
// Blocks at or above 'active' return before any load (as the padding blocks
// of vLLM's fused_moe_kernel do); the others read one page per warp.
extern "C" __global__ void settle_waves_idle(const uint4* __restrict__ data,
                                             unsigned active, unsigned* out)
{
    if (blockIdx.x >= active) return;
    const unsigned thread = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned warp = thread / 32;
    const unsigned lane = threadIdx.x % 32;
    const uint4 v = data[static_cast<std::uint64_t>(warp) * 256 + lane * 8];
    out[thread] = v.x ^ (v.y << 1) ^ (v.z << 2) ^ (v.w << 3);
}
