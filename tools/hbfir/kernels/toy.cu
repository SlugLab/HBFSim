// Toy kernels shared by the CUDA (PTX) and HIP (AMDGPU) frontends of HBF-IR.
// The same source is compiled twice:
//   nvcc -ptx -arch=sm_120            -> PTX for the PTX frontend
//   clang -x hip --cuda-device-only -nogpulib -nogpuinc --offload-arch=gfx942
//         -emit-llvm -S               -> AMDGPU LLVM IR for the AMDGPU frontend
// -nogpuinc leaves out the HIP headers, so the HIP side uses clang builtins.
#if defined(__HIP__)
#define HBF_KERNEL extern "C" __attribute__((global))
#define HBF_GID() (__builtin_amdgcn_workgroup_id_x() * (unsigned)__builtin_amdgcn_workgroup_size_x() + __builtin_amdgcn_workitem_id_x())
#else
#define HBF_KERNEL extern "C" __global__
#define HBF_GID() (blockIdx.x * blockDim.x + threadIdx.x)
#endif

// Dependent chain: every load's address comes from the previous load.
// With next[] laid out one hop per 4 KiB page, each hop is a first touch.
HBF_KERNEL void hbf_chain(const unsigned* __restrict__ next, unsigned* __restrict__ out, int steps)
{
    unsigned i = HBF_GID();
    unsigned p = i;
    for (int s = 0; s < steps; ++s) p = next[p];
    out[i] = p;
}

// Streaming: one independent load per thread.
HBF_KERNEL void hbf_stream(const float* __restrict__ in, float* __restrict__ out, unsigned n)
{
    unsigned i = HBF_GID();
    if (i < n) out[i] = in[i] * 2.0f + 1.0f;
}

// Four independent loads, consumed together: their modeled latencies overlap.
HBF_KERNEL void hbf_mlp4(const unsigned* __restrict__ in, unsigned* __restrict__ out, unsigned stride)
{
    unsigned i = HBF_GID();
    unsigned a = in[i];
    unsigned b = in[i + stride];
    unsigned c = in[i + 2 * stride];
    unsigned d = in[i + 3 * stride];
    out[i] = a + b + c + d;
}

#if !defined(__HIP__)
#include <cuda_pipeline.h>
// Dependent chain through cp.async into shared memory (sm_80+).
HBF_KERNEL void hbf_cpasync_chain(const unsigned* __restrict__ next, unsigned* __restrict__ out, int steps)
{
    __shared__ unsigned buf[1024];
    unsigned t = threadIdx.x;
    unsigned p = HBF_GID();
    for (int s = 0; s < steps; ++s) {
        __pipeline_memcpy_async(&buf[t], &next[p], sizeof(unsigned));
        __pipeline_commit();
        __pipeline_wait_prior(0);
        p = buf[t];
    }
    out[HBF_GID()] = p;
}

// Two-stage cp.async pipeline: copy tile k+1 while consuming tile k
// (cp.async.wait_group 1).
HBF_KERNEL void hbf_cpasync_pipe(const unsigned* __restrict__ in, unsigned* __restrict__ out, int tiles, unsigned tile_stride)
{
    __shared__ unsigned buf[2][1024];
    unsigned t = threadIdx.x;
    unsigned acc = 0;
    __pipeline_memcpy_async(&buf[0][t], &in[t], sizeof(unsigned));
    __pipeline_commit();
    for (int k = 0; k < tiles; ++k) {
        if (k + 1 < tiles)
            __pipeline_memcpy_async(&buf[(k + 1) & 1][t], &in[(k + 1) * tile_stride + t], sizeof(unsigned));
        __pipeline_commit();
        __pipeline_wait_prior(1);
        acc += buf[k & 1][t];
    }
    out[HBF_GID()] = acc;
}
#endif
