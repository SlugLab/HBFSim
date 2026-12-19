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
// Only lane one reads the registered page. Lane zero settles the warp.
extern "C" __global__ void settle_lane(const uint4* data, unsigned* out)
{
    out[threadIdx.x] = data[threadIdx.x * 256].x;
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
// Every block reads the same pages: warp w of a block reads page w (8 pages
// for 256-thread blocks). Launched with several waves of blocks: the first
// wave fetches the pages, later waves find them fetched in this launch.
extern "C" __global__ void settle_reread(const uint4* __restrict__ data, unsigned* out)
{
    const unsigned thread = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned lane = threadIdx.x % 32;
    const std::uint64_t page = threadIdx.x / 32;
    const uint4 v = data[page * 256 + lane * 8];
    out[thread] = v.x ^ (v.y << 1) ^ (v.z << 2) ^ (v.w << 3);
}
// Warp w reads page w, then works (spins) for 'ns' nanoseconds: a kernel
// whose own run time covers (or not) the transfer of its pages.
extern "C" __global__ void settle_spin(const uint4* __restrict__ data, unsigned ns,
                                       unsigned* out)
{
    const unsigned thread = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned warp = thread / 32;
    const unsigned lane = threadIdx.x % 32;
    const uint4 v = data[static_cast<std::uint64_t>(warp) * 256 + lane * 8];
    unsigned long long begin, t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(begin));
    do {
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    } while (t - begin < ns);
    out[thread] = v.x ^ (v.y << 1) ^ (v.z << 2) ^ (v.w << 3);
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
}// Every block reads the same 8 pages (warp w reads page w, 256-thread
// blocks), so the first wave fetches them and every later wave is busy
// without claiming; blocks [first, end) also read page 8 + w. Launched with
// many waves and [first, end) one late wave: two waves claim pages (the
// first and the late one), so the launch is charged two latencies. Writes
// are block-independent at out[0..blockDim) and, for [first, end), at
// out[1 << 19 + (block - first) * blockDim + thread].
extern "C" __global__ void settle_late_wave(const uint4* __restrict__ data, unsigned first,
                                            unsigned end, unsigned* out)
{
    const unsigned lane = threadIdx.x % 32;
    const std::uint64_t page = threadIdx.x / 32;
    const uint4 v = data[page * 256 + lane * 8];
    unsigned value = v.x ^ (v.y << 1) ^ (v.z << 2) ^ (v.w << 3);
    if (blockIdx.x < first || blockIdx.x >= end) {
        out[threadIdx.x] = value;
        return;
    }
    const uint4 w = data[(page + 8) * 256 + lane * 8];
    value = value * 33 + (w.x ^ (w.y << 1) ^ (w.z << 2) ^ (w.w << 3));
    out[(1u << 19) + (blockIdx.x - first) * blockDim.x + threadIdx.x] = value;
}// Warp w reads pages 4w .. 4w+3: lanes 8j .. 8j+7 read 16 bytes each of
// page 4w + j, so one load instruction reads 128 bytes of each page (the
// request size the bandwidth-by-request-size table is indexed by).
extern "C" __global__ void settle_request(const uint4* __restrict__ data, unsigned* out)
{
    const unsigned thread = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned warp = thread / 32, lane = threadIdx.x % 32;
    const std::uint64_t page = 4ULL * warp + lane / 8;
    const uint4 v = data[page * 256 + lane % 8];
    out[thread] = v.x ^ (v.y << 1) ^ (v.z << 2) ^ (v.w << 3);
}// As settle_request, but each page is read as two rows 1,536 bytes apart
// (a weight matrix whose rows are not page-aligned): lanes 8j .. 8j+3 read
// 64 bytes at the page's start, lanes 8j+4 .. 8j+7 64 bytes at 1,536. One
// instruction reads 128 bytes of the page in two 64-byte requests.
extern "C" __global__ void settle_request_rows(const uint4* __restrict__ data, unsigned* out)
{
    const unsigned thread = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned warp = thread / 32, lane = threadIdx.x % 32;
    const std::uint64_t page = 4ULL * warp + lane / 8;
    const unsigned row = (lane % 8) / 4, chunk = lane % 4;
    const uint4 v = data[page * 256 + row * 96 + chunk];
    out[thread] = v.x ^ (v.y << 1) ^ (v.z << 2) ^ (v.w << 3);
}
