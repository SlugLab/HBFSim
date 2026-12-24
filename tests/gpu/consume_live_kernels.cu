// Kernels for tests/gpu/consume_live_test.cpp (FAST settle with the
// consume-point wait). Compiled to PTX without the device helper; the test
// runs them natively and after the PTX pass. A page is 4 KiB = 256 uint4.
// Copies use the 16-byte cp.async form Triton emits (with a src-size
// operand); the commit and wait instructions are written out so their place
// in the PTX is the place in this source.
#include <cstdint>

namespace {

__device__ __forceinline__ void copy16(void* shared, const void* global)
{
    const unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(shared));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(global), "r"(16)
                 : "memory");
}
__device__ __forceinline__ void commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wait_group()
{
    asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}
__device__ __forceinline__ unsigned long long now()
{
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
// Work that does not depend on the copies: spin for ns nanoseconds.
__device__ __noinline__ void compute_for(unsigned long long ns)
{
    const auto begin = now();
    while (now() - begin < ns) {
    }
}
__device__ __forceinline__ unsigned mix(uint4 v) { return v.x ^ (v.y * 3) ^ (v.z * 5) ^ (v.w * 7); }

}  // namespace

// Timestamp each lane immediately after wait_group, before any barrier
// can hide a premature return by the other lanes copying the same page.
extern "C" __global__ void consume_page_peers(const uint4* data, unsigned* out)
{
    __shared__ uint4 buffer[32];
    const unsigned lane = threadIdx.x;
    const auto start = now();
    copy16(&buffer[lane], data + lane * 8);
    commit();
    wait_group<0>();
    out[lane] = static_cast<unsigned>(now() - start);
    out[32 + lane] = mix(buffer[lane]);
}

// Each warp copies two pages (2w, 2w+1) in one commit group, then waits.
extern "C" __global__ void consume_pair(const uint4* __restrict__ data, unsigned* out)
{
    __shared__ uint4 buffer[2 * 256];
    const unsigned thread = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned warp = thread / 32, lane = threadIdx.x % 32;
    const std::uint64_t page = 2ULL * warp;
    copy16(&buffer[threadIdx.x], data + page * 256 + lane * 8);
    copy16(&buffer[256 + threadIdx.x], data + (page + 1) * 256 + lane * 8);
    commit();
    wait_group<0>();
    __syncwarp();
    out[thread] = mix(buffer[threadIdx.x]) + 3 * mix(buffer[256 + threadIdx.x]);
}

// The time once v is there, without a branch: before one the pass settles all
// pending loads.
__device__ __forceinline__ unsigned long long now_after(unsigned v)
{
    unsigned long long t;
    asm volatile("{\n.reg .pred %%ct_p;\nsetp.ne.u32 %%ct_p, %1, 0x7ffffff1;\nmov.u64 %0, 0;\n"
                 "@%%ct_p mov.u64 %0, %%globaltimer;\n}" : "=&l"(t) : "r"(v) : "memory");
    return t;
}
// One warp loads page 0, then page 1, and uses page 0 (reverse: page 1) first.
// Lanes 0-15 write when the first value was there, the others the second.
template <bool Reverse> __device__ __forceinline__ void two_loads(const uint4* data, unsigned* out)
{
    const unsigned lane = threadIdx.x;
    const auto start = now();
    const uint4 a = __ldcg(data + lane * 8);
    const uint4 b = __ldcg(data + 256 + lane * 8);
    const auto first = now_after(Reverse ? b.x : a.x);
    const auto second = now_after(Reverse ? a.x : b.x);
    out[lane] = static_cast<unsigned>((lane < 16 ? first : second) - start);
}
extern "C" __global__ void consume_two(const uint4* __restrict__ data, unsigned* out) { two_loads<false>(data, out); }
extern "C" __global__ void consume_two_reverse(const uint4* __restrict__ data, unsigned* out) { two_loads<true>(data, out); }
// The same with page 1 behind a branch that page 0 does not decide.
extern "C" __global__ void consume_two_branch(const uint4* __restrict__ data, unsigned both, unsigned* out)
{
    const unsigned lane = threadIdx.x;
    const auto start = now();
    const uint4 a = __ldcg(data + lane * 8);
    uint4 b = make_uint4(0, 0, 0, 0);
    if (both) b = __ldcg(data + 256 + lane * 8);
    const auto first = now_after(a.x);
    const auto second = now_after(b.x);
    out[lane] = static_cast<unsigned>((lane < 16 ? first : second) - start);
}

// Every block copies the same pages: warp w of a block copies pages 2w and
// 2w+1 in one group (16 pages for 256-thread blocks). Launched with several
// waves of blocks: only the first wave finds the pages unfetched.
extern "C" __global__ void consume_reread(const uint4* __restrict__ data, unsigned* out)
{
    __shared__ uint4 buffer[2 * 256];
    const unsigned thread = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned lane = threadIdx.x % 32;
    const std::uint64_t page = 2ULL * (threadIdx.x / 32);
    copy16(&buffer[threadIdx.x], data + page * 256 + lane * 8);
    copy16(&buffer[256 + threadIdx.x], data + (page + 1) * 256 + lane * 8);
    commit();
    wait_group<0>();
    __syncwarp();
    out[thread] = mix(buffer[threadIdx.x]) + 3 * mix(buffer[256 + threadIdx.x]);
}

// Every warp walks the same pages: in step i, lanes 0-7 copy from page i, which
// is there, and lanes 8-31 from page i+1, which one of the warps has just asked
// for. Part of each warp waits for another warp's claim, the rest does not.
extern "C" __global__ void consume_straddle(const uint4* __restrict__ data, unsigned k, unsigned* out)
{
    __shared__ uint4 buffer[256];
    const unsigned thread = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned lane = threadIdx.x % 32;
    unsigned sum = 0;
    for (unsigned i = 0; i < k; ++i) {
        copy16(&buffer[threadIdx.x], data + (i + 1) * 256ULL - 8 + lane);
        commit();
        wait_group<0>();
        __syncthreads();
        sum = sum * 31 + mix(buffer[threadIdx.x]);
        __syncthreads();
    }
    out[thread] = sum;
}

// Each warp copies one page, computes for 'ns', then waits for the copy.
extern "C" __global__ void consume_overlap(const uint4* __restrict__ data, unsigned ns, unsigned* out)
{
    __shared__ uint4 buffer[256];
    const unsigned thread = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned warp = thread / 32, lane = threadIdx.x % 32;
    copy16(&buffer[threadIdx.x], data + std::uint64_t{warp} * 256 + lane * 8);
    commit();
    compute_for(ns);
    wait_group<0>();
    __syncwarp();
    out[thread] = mix(buffer[threadIdx.x]);
}

// Ordinary load of one page per warp, 'ns' of independent work, then the use.
extern "C" __global__ void consume_load(const uint4* __restrict__ data, unsigned ns, unsigned* out)
{
    const unsigned thread = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned warp = thread / 32, lane = threadIdx.x % 32;
    const unsigned* p = reinterpret_cast<const unsigned*>(data + std::uint64_t{warp} * 256 + lane * 8);
    unsigned v;
    asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    // A PTX nanosleep can last anywhere from zero to twice its operand.
    // Recheck the independent work budget and request at most half the
    // remainder. Keep this straight-line so the pass waits only at v's use.
    const auto start = now();
#pragma unroll
    for (unsigned i = 0; i < 16; ++i) {
        const auto elapsed = static_cast<unsigned>(now() - start);
        __nanosleep((ns - min(ns, elapsed)) / 2);
    }
    out[thread] = v * 2654435761u;
}

// Software pipeline, prefetch distance 1: warp w reads pages w*k .. w*k+k-1;
// iteration i issues page i+1 and waits for page i.
extern "C" __global__ void consume_pipeline(const uint4* __restrict__ data, unsigned k, unsigned* out)
{
    __shared__ uint4 buffer[2 * 256];
    const unsigned thread = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned warp = thread / 32, lane = threadIdx.x % 32;
    const std::uint64_t first = std::uint64_t{warp} * k;
    copy16(&buffer[threadIdx.x], data + first * 256 + lane * 8);
    commit();
    unsigned sum = 0;
    for (unsigned i = 0; i < k; ++i) {
        if (i + 1 < k) {
            copy16(&buffer[((i + 1) % 2) * 256 + threadIdx.x], data + (first + i + 1) * 256 + lane * 8);
        }
        commit();
        wait_group<1>();
        __syncwarp();
        sum = sum * 31 + mix(buffer[(i % 2) * 256 + threadIdx.x]);
        __syncwarp();
    }
    out[thread] = sum;
}
