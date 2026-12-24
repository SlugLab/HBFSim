// Kernels for tests/gpu/flash_live_test.cpp. A page is
// 4 KiB = 256 uint4.
#include <cstdint>

// One warp per block: block b reads one word of page b and uses it.
extern "C" __global__ void burst(const unsigned* __restrict__ data, unsigned* out)
{
    const auto lane = threadIdx.x;
    out[blockIdx.x * 32 + lane] = data[std::uint64_t{blockIdx.x} * 1024 + lane] * 3 + lane;
}

// The same through a 16-byte asynchronous copy, as Triton's kernels read.
extern "C" __global__ void burst_copy(const uint4* __restrict__ data, unsigned* out)
{
    __shared__ uint4 buffer[32];
    const auto lane = threadIdx.x;
    const unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(&buffer[lane]));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst),
                 "l"(data + std::uint64_t{blockIdx.x} * 256 + lane), "r"(16) : "memory");
    asm volatile("cp.async.commit_group;" ::: "memory");
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    const auto v = buffer[lane];
    out[blockIdx.x * 32 + lane] = v.x ^ (v.y * 3) ^ (v.z * 5) ^ (v.w * 7);
}

// Dependent reads: every hop's page index comes from the page before.
extern "C" __global__ void chase(const unsigned* __restrict__ data, unsigned* out, unsigned hops)
{
    unsigned page = threadIdx.x / 32;
    for (unsigned i = 0; i < hops; ++i) page = data[std::uint64_t{page} * 1024 + threadIdx.x % 32];
    out[threadIdx.x] = page;
}

// A streaming read: every warp sums whole pages one after another.
extern "C" __global__ void stream(const uint4* __restrict__ data, unsigned* out, unsigned pages)
{
    const auto lane = threadIdx.x % 32, warps = gridDim.x * blockDim.x / 32;
    unsigned sum = 0;
    for (unsigned page = blockIdx.x * blockDim.x / 32 + threadIdx.x / 32; page < pages; page += warps) {
        const auto* p = data + std::uint64_t{page} * 256 + lane * 8;
        for (unsigned i = 0; i < 8; ++i) sum += p[i].x ^ (p[i].y * 3) ^ (p[i].z * 5) ^ (p[i].w * 7);
    }
    out[(blockIdx.x * blockDim.x + threadIdx.x) % (1u << 20)] = sum;
}
