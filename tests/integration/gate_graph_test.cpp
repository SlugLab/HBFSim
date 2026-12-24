// The launch gate and CUDA graphs: the kernels of a graph are admitted by the
// rules for launches, when the graph is recorded, when it is instantiated and, if
// ranges, sessions or arguments have changed since, when it is replayed. Every
// replay leaves a coverage record, without a system call. Fake driver, no GPU;
// the numbering of rewritten kernels is tested in tests/gpu/graph_live_test.cpp.
//
// usage: gate_graph_test <launch-gate.so> <work-dir>
#include <cuda.h>
#include <dlfcn.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include <hbfsim/launch_gate_abi.hpp>

extern "C" {
void fakeCudaSetCurrentDomain(std::uintptr_t context, int device);
int fakeCudaLaunchCount();
int fakeCudaExecutableGraphs();
}

std::atomic<long> system_calls{0};
extern "C" ssize_t write(int fd, const void* data, size_t bytes)
{
    ++system_calls;
    return ::syscall(SYS_write, fd, data, bytes);
}

namespace {

int failures = 0;
void check(bool condition, const char* expression, int line)
{
    if (condition) return;
    std::cerr << "gate_graph CHECK failed at line " << line << ": " << expression << '\n';
    ++failures;
}
#define CHECK(expression) check(static_cast<bool>(expression), #expression, __LINE__)

int publish_ok(void*) noexcept { return 0; }

constexpr std::uintptr_t kOwner = 0xA11CE, kContext = 0xCA00;
constexpr int kDevice = 3;
constexpr std::uintptr_t kBegin = 0x40000000, kEnd = kBegin + (1u << 20);
const auto kFunction = reinterpret_cast<CUfunction>(0x5000);
const auto kStream = reinterpret_cast<CUstream>(0x7000);

CUresult launch(std::uintptr_t pointer, CUstream stream = nullptr)
{
    void* parameters[] = {&pointer};
    return cuLaunchKernel(kFunction, 2, 1, 1, 1, 1, 1, 0, stream, parameters, nullptr);
}

struct Kernel {
    std::uintptr_t pointer;
    void* list[1]{&pointer};
    CUDA_KERNEL_NODE_PARAMS params{};
    explicit Kernel(std::uintptr_t p) : pointer(p)
    {
        params.func = kFunction;
        params.gridDimX = params.gridDimY = params.gridDimZ = params.blockDimX = params.blockDimY = params.blockDimZ = 1;
        params.kernelParams = list;
    }
    Kernel(const Kernel&) = delete;
};

CUgraph graph_of(const std::vector<std::uintptr_t>& pointers, CUgraphNode* last = nullptr)
{
    CUgraph graph{};
    CHECK(cuGraphCreate(&graph, 0) == CUDA_SUCCESS);
    CUgraphNode node{};
    for (const auto pointer : pointers) {
        const Kernel kernel(pointer);
        CHECK(cuGraphAddKernelNode(&node, graph, nullptr, 0, &kernel.params) == CUDA_SUCCESS);
    }
    if (last != nullptr) *last = node;
    return graph;
}

std::vector<std::string> records()
{
    reinterpret_cast<int (*)()>(dlsym(RTLD_DEFAULT, "hbfsim_coverage_flush_v1"))();
    std::ifstream input(std::getenv("HBFSIM_COVERAGE_PATH"));
    std::vector<std::string> lines;
    for (std::string line; std::getline(input, line);) lines.push_back(line);
    return lines;
}
bool has(const std::string& line, const std::string& text) { return line.find(text) != std::string::npos; }

int child()
{
    const auto* api = static_cast<const hbfsim::LaunchGateApiV3*>(reinterpret_cast<hbfsim::LaunchGateGetApi>(
        dlsym(RTLD_DEFAULT, "hbfsim_launch_gate_get_api"))(hbfsim::kLaunchGateAbiVersion));
    CHECK(api != nullptr);
    if (api == nullptr) return 1;
    fakeCudaSetCurrentDomain(kContext, kDevice);
    CUmodule module = nullptr;
    CHECK(cuModuleLoadDataEx(&module, "plain-module", 0, nullptr, nullptr) == CUDA_SUCCESS);
    const auto range = [&](std::uint64_t generation, hbfsim::LaunchGateRangePolicy policy) {
        return api->register_range_with_policy(kOwner, generation, kBegin, kEnd, policy, publish_ok, nullptr);
    };

    // Recorded and instantiated before any range exists.
    CUgraphNode node{};
    const auto inside = graph_of({kEnd, kBegin + 64}, &node), outside = graph_of({kEnd, kEnd + 64});
    CUgraphExec in{}, out{};
    CHECK(cuGraphInstantiate(&in, inside, 0) == CUDA_SUCCESS && cuGraphInstantiate(&out, outside, 0) == CUDA_SUCCESS);
    int ran = fakeCudaLaunchCount();
    CHECK(cuGraphLaunch(in, nullptr) == CUDA_SUCCESS && cuGraphLaunch(out, nullptr) == CUDA_SUCCESS);
    CHECK(cuGraphLaunch(reinterpret_cast<CUgraphExec>(0x123), nullptr) == CUDA_SUCCESS);
    CHECK(fakeCudaLaunchCount() == ran + 3);

    std::uint64_t control_word = 0, generation = 0;
    const auto alias = reinterpret_cast<std::uintptr_t>(&control_word);
    CHECK(api->activate(kOwner, alias, kContext, kDevice, &generation) == 0);
    CHECK(range(generation, hbfsim::LaunchGateRangePolicy::LegacyStrict) == 0);

    // A strict range: a launch of this kernel with a pointer into it is refused,
    // and so is every graph that contains one.
    ran = fakeCudaLaunchCount();
    CHECK(launch(kBegin + 64) == CUDA_ERROR_NOT_SUPPORTED);
    for (int i = 0; i < 3; ++i) {
        CHECK(cuGraphLaunch(in, nullptr) == CUDA_ERROR_NOT_SUPPORTED);
        CHECK(cuGraphLaunch(out, nullptr) == CUDA_SUCCESS);
    }
    CHECK(fakeCudaLaunchCount() == ran + 3);
    CHECK(has(records().back(), "\"graph\":\"launch\",\"graph_kernels\":2,\"graph_modeled\":0"));
    // A graph that the gate has not seen may contain anything.
    CHECK(cuGraphLaunch(reinterpret_cast<CUgraphExec>(0x123), nullptr) == CUDA_ERROR_NOT_SUPPORTED);
    // Instantiation, by any entry point.
    const int graphs = fakeCudaExecutableGraphs();
    CUgraphExec refused{};
    CHECK(cuGraphInstantiate(&refused, inside, 0) == CUDA_ERROR_NOT_SUPPORTED && refused == nullptr);
    CHECK(fakeCudaExecutableGraphs() == graphs);
    CHECK(has(records().back(), "\"allowed\":false") && has(records().back(), "\"graph\":\"capture\""));
    // Recording.
    CUgraph recorded{};
    CHECK(cuStreamBeginCapture(kStream, CU_STREAM_CAPTURE_MODE_GLOBAL) == CUDA_SUCCESS);
    CHECK(launch(kEnd, kStream) == CUDA_SUCCESS);
    CHECK(has(records().back(), "\"allowed\":true") && has(records().back(), "\"graph\":\"capture\""));
    CHECK(launch(kBegin + 64, kStream) == CUDA_ERROR_NOT_SUPPORTED);
    CHECK(has(records().back(), "\"allowed\":false") && has(records().back(), "\"graph\":\"capture\""));
    CHECK(launch(kEnd) == CUDA_SUCCESS && !has(records().back(), "graph"));  // another stream
    CHECK(cuStreamEndCapture(kStream, &recorded) == CUDA_SUCCESS);
    CHECK(launch(kEnd, kStream) == CUDA_SUCCESS && !has(records().back(), "graph"));

    // New arguments of a node, one of them refused.
    const Kernel moved(kEnd + 128), back(kBegin);
    CHECK(cuGraphExecKernelNodeSetParams(in, node, &moved.params) == CUDA_SUCCESS);
    CHECK(cuGraphLaunch(in, nullptr) == CUDA_SUCCESS);
    CHECK(cuGraphExecKernelNodeSetParams(in, node, &back.params) == CUDA_SUCCESS);
    CHECK(cuGraphLaunch(in, nullptr) == CUDA_ERROR_NOT_SUPPORTED);
    CUgraphExecUpdateResultInfo info{};
    CHECK(cuGraphExecUpdate(in, outside, &info) == CUDA_SUCCESS && cuGraphLaunch(in, nullptr) == CUDA_SUCCESS);
    CHECK(cuGraphExecUpdate(in, inside, &info) == CUDA_SUCCESS && cuGraphLaunch(in, nullptr) == CUDA_ERROR_NOT_SUPPORTED);

    // Without the range the same graph runs again; with a timing range it runs
    // unmodeled, as a launch would, and says so for every replay.
    CHECK(api->unregister_range(kOwner, generation, kBegin, kEnd, publish_ok, nullptr) == 0);
    CHECK(cuGraphLaunch(in, nullptr) == CUDA_SUCCESS);
    std::uintptr_t token = 0;
    CHECK(api->begin_retire(kOwner, generation, &token) == 0 && api->invalidate_retire(token) == 0 &&
          api->finish_retire(token) == 0);
    CHECK(api->activate(kOwner, alias, kContext, kDevice, &generation) == 0);
    CHECK(range(generation, hbfsim::LaunchGateRangePolicy::TimingBacked) == 0);
    CHECK(cuGraphLaunch(in, nullptr) == CUDA_SUCCESS);
    const auto before = records().size();
    const long calls = system_calls.load();
    constexpr int kReplays = 1000;
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < kReplays; ++i) (void)cuGraphLaunch(in, nullptr);
    const std::chrono::duration<double, std::nano> spent = std::chrono::steady_clock::now() - start;
    std::cout << "gate_graph: " << spent.count() / kReplays << " ns for each of " << kReplays << " replays, "
              << system_calls.load() - calls << " writes\n";
    const auto lines = records();
    CHECK(lines.size() == before + kReplays);
    CHECK(has(lines.back(), "\"opaque_unmodeled\":true") && has(lines.back(), "\"graph\":\"launch\"") &&
          lines.back() == lines[before]);
    // The background thread may write once in this time.
    CHECK(system_calls.load() - calls < 20);

    unsigned long long made = 0, launches = 0, denied = 0, numbered = 0;
    const auto statistics = reinterpret_cast<int (*)(unsigned long long*, unsigned long long*, unsigned long long*,
                                                     unsigned long long*)>(dlsym(RTLD_DEFAULT, "hbfsim_graph_launches_v1"));
    CHECK(statistics != nullptr && statistics(&made, &launches, &denied, &numbered) == 0);
    CHECK(made == 3 && launches == 2 + 3 + 1 + 1 + 1 + 1 + kReplays && denied == 3 + 1 + 1 + 1 && numbered == 0);

    // A destroyed graph is forgotten, with its handle.
    CHECK(cuGraphExecDestroy(in) == CUDA_SUCCESS && cuGraphExecDestroy(out) == CUDA_SUCCESS);
    CHECK(cuGraphLaunch(reinterpret_cast<CUgraphExec>(0x456), nullptr) == CUDA_ERROR_NOT_SUPPORTED);
    if (failures != 0) return 1;
    std::cout << "gate_graph: all checks passed\n";
    return 0;
}

}  // namespace

int main(int argc, char** argv)
{
    if (std::getenv("HBFSIM_GATE_GRAPH_CHILD") != nullptr) return child();
    if (argc != 3) {
        std::cerr << "usage: " << argv[0] << " <launch-gate.so> <work-dir>\n";
        return 2;
    }
    const std::filesystem::path directory = argv[2];
    std::filesystem::remove_all(directory);
    std::filesystem::create_directories(directory);
    std::string preload = std::filesystem::absolute(argv[1]).string();
    if (const char* existing = std::getenv("LD_PRELOAD"); existing && *existing) preload += std::string(":") + existing;
    ::setenv("LD_PRELOAD", preload.c_str(), 1);
    ::setenv("HBFSIM_GATE_GRAPH_CHILD", "1", 1);
    for (const char* name : {"HBFSIM_PASS_MANIFEST_PATH", "HBFSIM_INSTRUMENTATION_POLICY", "HBFSIM_COVERAGE_SYNC"}) ::unsetenv(name);
    ::setenv("HBFSIM_COVERAGE_PATH", (directory / "coverage.jsonl").c_str(), 1);
    ::execv("/proc/self/exe", argv);
    std::perror("execv");
    return 2;
}
