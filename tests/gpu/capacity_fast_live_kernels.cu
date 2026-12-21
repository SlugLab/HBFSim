// Kernels of the FAST capacity GPU test (capacity_fast_live_test.cpp). Each
// thread reads a word of page (first_page + warp % pages) and a 16-byte vector
// of the next page; data is a capacity range (logical addresses) in the
// instrumented run and an ordinary device buffer in the native run.
#include <cstdint>

extern "C" __global__ void cap_read(const unsigned* data, unsigned first_page, unsigned pages,
                                    unsigned* out)
{
    const unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned warp = tid / 32;
    const unsigned lane = tid % 32;
    const unsigned p1 = first_page + warp % pages;
    const unsigned p2 = first_page + (warp + 1) % pages;
    const unsigned a = data[p1 * 1024u + lane * 32u + warp % 7u];
    const uint4 b = reinterpret_cast<const uint4*>(data)[p2 * 256u + lane * 8u];
    out[tid] = a ^ b.x ^ (b.y << 1) ^ (b.z << 2) ^ (b.w << 3) ^ tid;
}

// Holds its frames: each thread reads a word of page first_page + warp %
// pages, reports it in arrived[tid] (nonzero), waits until *release is
// nonzero, then reads a second word of the same page (through the frame it
// translated first). While it waits, every page it read belongs to a running
// launch: the host must not give their frames to other pages.
extern "C" __global__ void cap_hold(const unsigned* data, unsigned first_page, unsigned pages,
                                    volatile unsigned* arrived, volatile unsigned* release,
                                    unsigned* out)
{
    const unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned warp = tid / 32;
    const unsigned lane = tid % 32;
    const unsigned p = first_page + warp % pages;
    const unsigned a = data[p * 1024u + lane * 32u + warp % 7u];
    arrived[tid] = a | 0x80000000u;
    __threadfence_system();
    unsigned r;
    while ((r = *release) == 0) {
        __nanosleep(1000);
    }
    // r is 1: the index depends on it so the read cannot move before the wait.
    const unsigned b = data[p * 1024u + lane * 32u + 16u + warp % 5u + (r - 1u)];
    out[tid] = a ^ (b << 1) ^ tid;
}