// Host cost per kernel launch: N launches of an empty kernel with 12 pointer
// and scalar parameters (the shape of a typical PyTorch/vLLM elementwise
// launch) through the CUDA runtime, timed on the host.  Run it natively and
// under scripts/run_with_bpftime.sh to see what the agent and the launch gate
// add per launch for launches that touch no registered range.
//
// The kernel and its launches live in a shared library, as PyTorch's do
// (host_launch_bench_main.cpp only calls hlb_run).
// usage: host_launch_bench [launches] [warmup]
// prints one JSON line: {"launches":N,"issue_seconds":I,"seconds":S,"us_per_launch":U}
#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>

__global__ void host_launch_bench_empty(float* a, const float* b, const float* c,
                                        int* d, const int* e, long long n,
                                        float alpha, float beta, int stride,
                                        void* f, const void* g, unsigned flags)
{
    if (n < 0 && threadIdx.x == 0) {
        a[0] = b[0] + c[0] + alpha + beta + static_cast<float>(stride + flags);
        d[0] = e[0];
        *static_cast<char*>(f) = *static_cast<const char*>(g);
    }
}

extern "C" __attribute__((visibility("default"))) int hlb_run(long launches, long warmup)
{
    float* buffer = nullptr;
    if (cudaMalloc(&buffer, 1 << 20) != cudaSuccess) {
        std::fprintf(stderr, "cudaMalloc failed\n");
        return 1;
    }
    cudaStream_t stream;
    cudaStreamCreate(&stream);
    auto* ints = reinterpret_cast<int*>(buffer + 1024);
    auto launch = [&] {
        host_launch_bench_empty<<<1, 32, 0, stream>>>(
            buffer, buffer + 256, buffer + 512, ints, ints + 256, 0LL, 1.0f,
            2.0f, 3, buffer + 2048, buffer + 4096, 0u);
    };
    for (long i = 0; i < warmup; ++i) launch();
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
        std::fprintf(stderr, "warm-up launch failed: %s\n",
                     cudaGetErrorString(cudaGetLastError()));
        return 1;
    }
    const auto start = std::chrono::steady_clock::now();
    for (long i = 0; i < launches; ++i) launch();
    const auto issued = std::chrono::steady_clock::now();
    const auto status = cudaStreamSynchronize(stream);
    const auto stop = std::chrono::steady_clock::now();
    if (status != cudaSuccess || cudaGetLastError() != cudaSuccess) {
        std::fprintf(stderr, "launch failed\n");
        return 1;
    }
    const double issue = std::chrono::duration<double>(issued - start).count();
    const double total = std::chrono::duration<double>(stop - start).count();
    std::printf("{\"launches\":%ld,\"issue_seconds\":%.6f,\"seconds\":%.6f,"
                "\"us_per_launch\":%.3f}\n",
                launches, issue, total, 1e6 * issue / static_cast<double>(launches));
    cudaStreamDestroy(stream);
    cudaFree(buffer);
    return 0;
}
