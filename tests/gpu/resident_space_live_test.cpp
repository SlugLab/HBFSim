// GPU check of the resident capacity space (include/hbfsim/resident_space.hpp):
// a file larger than the frame pool is read by an unmodified kernel at its
// logical addresses. Sums must equal the file's after every replacement, a
// store must fault where the driver maps the space read-only, and a load
// outside the resident chunks must fail. Exit 77 without a GPU.
#include "../../src/cuda_runtime/resident_space.hpp"

#include <cuda.h>

#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <random>
#include <set>
#include <string>
#include <unistd.h>
#include <vector>

namespace {
#define REQUIRE(condition)                                                                    \
    do {                                                                                      \
        if (!(condition)) {                                                                   \
            std::fprintf(stderr, "REQUIRE failed at line %d: %s\n", __LINE__, #condition);    \
            std::exit(1);                                                                     \
        }                                                                                     \
    } while (false)

// sum(p, n, out): atomically adds p[thread] for thread < n.
const char* kSum = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry sum(.param .u64 p, .param .u32 n, .param .u64 out)
{
    .reg .b32 %r<8>;
    .reg .b64 %d<8>;
    .reg .pred %q;
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r1, %r2, %r3;
    ld.param.u32 %r5, [n];
    setp.ge.u32 %q, %r4, %r5;
    @%q ret;
    ld.param.u64 %d1, [p];
    mul.wide.u32 %d2, %r4, 8;
    add.u64 %d3, %d1, %d2;
    ld.global.u64 %d4, [%d3];
    ld.param.u64 %d5, [out];
    red.global.add.u64 [%d5], %d4;
    ret;
}
)";

constexpr std::uint64_t kChunk = 2ULL << 20;
constexpr std::uint32_t kChunks = 24, kFrames = 8;
constexpr std::uint64_t kBytes = kChunks * kChunk - 4096;  // the last chunk is short

CUresult sum(CUfunction f, std::uint64_t at, std::uint64_t bytes, CUdeviceptr out,
             std::uint64_t& value)
{
    auto n = static_cast<unsigned>(bytes / 8);
    void* args[] = {&at, &n, &out};
    value = 0;
    REQUIRE(cuMemsetD32(out, 0, 2) == CUDA_SUCCESS);
    if (const auto r = cuLaunchKernel(f, (n + 255) / 256, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr))
        return r;
    if (const auto r = cuCtxSynchronize()) return r;
    return cuMemcpyDtoH(&value, out, 8);
}
}  // namespace

int main()
{
    int devices = 0;
    if (cuInit(0) != CUDA_SUCCESS || cuDeviceGetCount(&devices) != CUDA_SUCCESS || devices == 0) {
        std::puts("{\"status\":\"SKIP\",\"reason\":\"no CUDA device\"}");
        return 77;
    }
    CUdevice device{};
    CUcontext context{};
    REQUIRE(cuDeviceGet(&device, 0) == CUDA_SUCCESS);
    REQUIRE(cuDevicePrimaryCtxRetain(&context, device) == CUDA_SUCCESS);
    REQUIRE(cuCtxSetCurrent(context) == CUDA_SUCCESS);
    CUmodule module{};
    CUfunction kernel{};
    CUdeviceptr out{};
    REQUIRE(cuModuleLoadData(&module, kSum) == CUDA_SUCCESS);
    REQUIRE(cuModuleGetFunction(&kernel, module, "sum") == CUDA_SUCCESS);
    REQUIRE(cuMemAlloc(&out, 8) == CUDA_SUCCESS);

    // Backing file with a header before the space.
    std::string path = "/tmp/hbfsim-space-XXXXXX";
    const int fd = ::mkstemp(path.data());
    REQUIRE(fd >= 0);
    constexpr std::uint64_t kHeader = 12288;
    std::vector<std::uint64_t> words(kBytes / 8);
    std::mt19937_64 random(3);
    for (auto& w : words) w = random();
    std::vector<char> header(kHeader, 'x');
    REQUIRE(::write(fd, header.data(), kHeader) == static_cast<ssize_t>(kHeader));
    REQUIRE(::write(fd, words.data(), kBytes) == static_cast<ssize_t>(kBytes));
    std::vector<std::uint64_t> expected(kChunks, 0);
    for (std::uint64_t i = 0; i < words.size(); ++i) expected[i * 8 / kChunk] += words[i];
    const auto length = [](std::uint32_t c) { return std::min(kChunk, kBytes - c * kChunk); };

    hbfsim_space_options options{};
    options.struct_size = sizeof(options);
    options.io_threads = 4;
    options.frame_bytes = kFrames * kChunk;
    hbfsim_space* space = nullptr;
    void* base = nullptr;
    // A file shorter than the space is refused.
    REQUIRE(hbfsim_space_open(path.c_str(), kHeader, kBytes + 1, &options, &space, &base) != HBFSIM_OK);
    REQUIRE(hbfsim_space_open(path.c_str(), kHeader, kBytes, &options, &space, &base) == HBFSIM_OK);
    ::close(fd);
    ::unlink(path.c_str());
    const auto address = reinterpret_cast<std::uint64_t>(base);
    using hbfsim::runtime::in_resident_space;
    REQUIRE(in_resident_space(address, kBytes) && in_resident_space(address + 4096, 8));
    REQUIRE(!in_resident_space(address - 1, 8) && !in_resident_space(address, kChunks * kChunk + 1));

    std::uint64_t value = 0;
    std::uint64_t fills = 0;
    for (int round = 0; round < 60; ++round) {
        std::set<std::uint32_t> want;
        const auto n = 1 + random() % kFrames;
        while (want.size() < n) want.insert(static_cast<std::uint32_t>(random() % kChunks));
        std::vector<hbfsim_span> spans;
        for (const auto c : want) spans.push_back({c * kChunk + 64, 128});
        REQUIRE(hbfsim_space_ensure(space, spans.data(), spans.size(), 0) == HBFSIM_OK);
        for (const auto c : want) {
            REQUIRE(sum(kernel, address + c * kChunk, length(c), out, value) == CUDA_SUCCESS);
            REQUIRE(value == expected[c]);
        }
    }
    const hbfsim_span all{0, kBytes};
    REQUIRE(hbfsim_space_ensure(space, &all, 1, 0) == HBFSIM_UNSUPPORTED);
    const hbfsim_span outside{kBytes, 1};
    REQUIRE(hbfsim_space_ensure(space, &outside, 1, 0) == HBFSIM_INVALID_ARGUMENT);
    hbfsim_space_stats stats{};
    stats.struct_size = sizeof(stats);
    REQUIRE(hbfsim_space_get_stats(space, &stats) == HBFSIM_OK);
    fills = stats.chunk_fills;
    REQUIRE(stats.calls == 60 && stats.chunk_requests == stats.chunk_hits + fills);
    REQUIRE(stats.resident_chunks == kFrames && stats.evictions == fills - kFrames);
    REQUIRE(stats.failures == 0 && stats.chunk_hits > 0);
    // The first eight chunks, then a load of the last one, which has no memory.
    const hbfsim_span first{0, kFrames * kChunk};
    REQUIRE(hbfsim_space_ensure(space, &first, 1, HBFSIM_SPACE_DRAINED) == HBFSIM_OK);
    CUresult store = CUDA_SUCCESS;
    if (stats.read_only) {
        store = cuMemsetD8(address, 0, 64);
        if (store == CUDA_SUCCESS) store = cuCtxSynchronize();
        REQUIRE(store != CUDA_SUCCESS);
    }
    const auto miss = sum(kernel, address + (kChunks - 1) * kChunk, 4096, out, value);
    REQUIRE(miss != CUDA_SUCCESS);
    std::printf("{\"status\":\"PASS\",\"fills\":%llu,\"read_only\":%u,\"store_error\":%d,"
                "\"miss_error\":%d}\n",
                static_cast<unsigned long long>(fills), stats.read_only, static_cast<int>(store),
                static_cast<int>(miss));
    std::fflush(stdout);
    std::_Exit(0);  // the fault ended the context
}
