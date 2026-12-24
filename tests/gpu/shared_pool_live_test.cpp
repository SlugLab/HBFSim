// Two independent CUDA processes use the same bandwidth budget. Fork before
// CUDA initialization so the test also runs on hosts with just one GPU.
#include "settle_live_fixture.hpp"
#include "../../src/cuda_runtime/shared_pool_service.hpp"
#include <algorithm>
#include <iostream>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

namespace {
using namespace settle_live;

void send_byte(int fd, char b)
{
    if (send(fd, &b, 1, MSG_NOSIGNAL) != 1) throw std::runtime_error("send");
}

char receive_byte(int fd)
{
    char b;
    if (read(fd, &b, 1) != 1) throw std::runtime_error("lost peer");
    return b;
}

int run(int fd, bool first)
{
    int count = 0;
    if (cuInit(0) != CUDA_SUCCESS || cuDeviceGetCount(&count) != CUDA_SUCCESS || !count)
        return 77;
    CUdevice gpu{};
    CUcontext context{};
    ck(cuDeviceGet(&gpu, 0), "device");
    ck(cuCtxCreate(&context, nullptr, 0, gpu), "context");
    {
        // 64 pages at 1 MiB/s occupy the link for exactly 250 ms. Both
        // modules load before the first reservation. Its accumulate-only
        // launch returns immediately, leaving a busy link for the peer.
        Fixture f(read_file(HBFSIM_SETTLE_LIVE_PTX), true, true);
        const Pool pool{2000, 1'000'000'000, 100, 1'048'576};
        const auto d = f.configure(pool, false, first ? fs::Mode::Accumulate : fs::Mode::Apply, {{0, 64}});
        hbfsim::shared_pool::Service service(std::getenv("HBFSIM_SHARED_POOL"),
                                              {kPage, d.link_transfer_ps, d.link_rtt_ns});
        if (!service.bind(f.area)) return 1;
        auto launch = [&](RunMode mode) {
            return f.launch(mode, "settle_waves", 8, 256, {&f.data, &f.out});
        };
        const auto native = launch(RunMode::Native);
        if (first) {
            if (receive_byte(fd) != 'r') return 1;
        } else {
            send_byte(fd, 'r');
            if (receive_byte(fd) != 'g') return 1;
        }
        const auto result = launch(first ? RunMode::Accumulate : RunMode::Apply);
        if (first) send_byte(fd, 'g');
        const auto& r = result.record;
        std::fprintf(stderr, "client=%d pages=%llu delay=%llu realized=%llu\n", first ? 1 : 2,
                     (unsigned long long)r.pages, (unsigned long long)r.delay_ns,
                     (unsigned long long)r.realized_ns);
        if (native.out != result.out || r.pages != 64 || service.launches != 1) return 1;
        if (first) {
            if (r.applied || r.realized_ns || r.delay_ns > 250'000'100) return 1;
        } else if (!r.applied || r.delay_ns < 350'000'000 || r.delay_ns > 500'000'100 ||
                   r.realized_ns < r.delay_ns) {
            std::fputs("second client did not wait for the shared link\n", stderr);
            return 1;
        }
    }
    ck(cuCtxDestroy(context), "destroy");
    return 0;
}
// The in-kernel wait: both clients read 64 pages at the same time. Each waits
// for its own 250 ms of transfers in the kernel; the one that asks the link's
// host second then waits for the other's. A run without waits reserves nothing.
int run_wait(int fd)
{
    int count = 0;
    if (cuInit(0) != CUDA_SUCCESS || cuDeviceGetCount(&count) != CUDA_SUCCESS || !count) return 77;
    CUdevice gpu{};
    CUcontext context{};
    ck(cuDeviceGet(&gpu, 0), "device");
    ck(cuCtxCreate(&context, nullptr, 0, gpu), "context");
    {
        auto request = Fixture::wait_request(read_file(HBFSIM_SETTLE_LIVE_PTX));
        request.fast_shared_link = true;
        Fixture f(request);
        f.shared = true;
        const Pool pool{2000, 1'000'000'000, 100, 1'048'576};
        auto launch = [&](RunMode mode) {
            return f.launch(mode, "settle_waves", 8, 256, {&f.data, &f.out});
        };
        const auto measure = [&](bool zero, bool together) {
            const auto d = f.configure(pool, zero, fs::Mode::Apply, {{0, 64}});
            hbfsim::shared_pool::Service service(std::getenv("HBFSIM_SHARED_POOL"),
                                                 {kPage, d.link_transfer_ps, d.link_rtt_ns});
            if (!service.bind(f.area)) throw std::runtime_error("bind");
            if (together) {  // both attached, then both start
                send_byte(fd, 'r');
                (void)receive_byte(fd);
            }
            auto l = launch(zero ? RunMode::Zero : RunMode::Apply);
            if (service.launches != (together && !zero ? 1U : 0U)) throw std::runtime_error("link reservations");
            if (together) {  // nobody leaves before both are done
                send_byte(fd, 'd');
                (void)receive_byte(fd);
            }
            return l;
        };
        const auto native = launch(RunMode::Native);
        const auto zero = measure(true, true);
        const auto shared = measure(false, true);
        if (native.out != zero.out || native.out != shared.out || shared.record.pages != 64 || zero.gpu_ms > 50) return 1;
        double mine = shared.gpu_ms, other = 0;
        if (send(fd, &mine, sizeof(mine), MSG_NOSIGNAL) != sizeof(mine) || read(fd, &other, sizeof(other)) != sizeof(other)) return 1;
        std::fprintf(stderr, "wait: shared %.1f ms, the other client %.1f ms\n", mine, other);
        const auto first = std::min(mine, other), second = std::max(mine, other);
        if (first < 245 || first > 330 || second < 440 || second > 560) return 1;
    }
    ck(cuCtxDestroy(context), "destroy");
    return 0;
}

// What asking the link's host costs a small launch that nobody delays: the time
// with another client attached, which reads nothing, less the time alone.
int run_ask(const char* path)
{
    int count = 0;
    if (cuInit(0) != CUDA_SUCCESS || cuDeviceGetCount(&count) != CUDA_SUCCESS || !count) return 77;
    CUdevice gpu{};
    CUcontext context{};
    ck(cuDeviceGet(&gpu, 0), "device");
    ck(cuCtxCreate(&context, nullptr, 0, gpu), "context");
    int result = 1;
    {
        auto request = Fixture::wait_request(read_file(HBFSIM_SETTLE_LIVE_PTX));
        request.fast_shared_link = true;
        Fixture f(request);
        f.shared = true;
        const auto d = f.configure({20000, 1'536'000'000'000, 300, 48'000'000'000}, false, fs::Mode::Apply, {{0, 64}});
        const hbfsim::shared_pool::Link link{kPage, d.link_transfer_ps, d.link_rtt_ns};
        hbfsim::shared_pool::Service service(path, link);
        if (!service.bind(f.area)) return 1;
        const auto middle = [&] {
            std::vector<double> all;
            for (int i = 0; i < 41; ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(3));  // the host thread sleeps between launches
                all.push_back(f.launch(RunMode::Apply, "settle_waves", 8, 256, {&f.data, &f.out}).gpu_ms * 1e3);
            }
            std::nth_element(all.begin(), all.begin() + 20, all.end());
            return all[20];
        };
        const auto alone = middle();
        const auto before = service.launches.load();
        hbfsim::shared_pool::Queue other(path, link);
        const auto attached = middle();
        std::fprintf(stderr, "ask: alone %.1f us, with another client %.1f us, %llu reservations\n", alone, attached,
                     (unsigned long long)service.launches.load());
        result = before == 0 && service.launches == 41 && attached < alone + 20 ? 0 : 1;
    }
    ck(cuCtxDestroy(context), "destroy");
    return result;
}

// Interactive worker for the opt-in two-host check. The controller waits
// for both native outputs before releasing a pair of instrumented reads.
int client(const char* ptx)
{
    ck(cuInit(0), "init");
    CUdevice gpu{};
    CUcontext context{};
    CUuuid uuid{};
    ck(cuDeviceGet(&gpu, 0), "device");
    ck(cuDeviceGetUuid(&uuid, gpu), "uuid");
    ck(cuCtxCreate(&context, nullptr, 0, gpu), "context");
    {
        Fixture f(read_file(ptx), true, true);
        const Pool pool{2000, 1'000'000'000, 100, 1'048'576};
        auto launch = [&](RunMode mode) {
            return f.launch(mode, "settle_waves", 8, 256, {&f.data, &f.out});
        };
        const auto native = launch(RunMode::Native);
        std::uint64_t sum = 0;
        for (auto v : native.out) sum += v;
        std::printf("{\"uuid\":\"");
        for (const auto b : uuid.bytes) std::printf("%02x", static_cast<unsigned char>(b));
        std::printf("\",\"native_sum\":%llu}\n", (unsigned long long)sum);
        std::fflush(stdout);

        std::string mode, path;
        while (std::cin >> mode >> path) {
            const bool zero = mode == "zero", apply = mode == "apply";
            if (!zero && !apply && mode != "accumulate")
                throw std::runtime_error("invalid pool test mode");
            const auto d = f.configure(pool, zero, apply ? fs::Mode::Apply : fs::Mode::Accumulate,
                                       {{0, 64}});
            hbfsim::shared_pool::Service service(path.c_str(), {kPage, d.link_transfer_ps,
                                                               d.link_rtt_ns});
            if (!service.bind(f.area)) throw std::runtime_error("bind shared link");
            const auto got = launch(zero ? RunMode::Zero :
                                    (apply ? RunMode::Apply : RunMode::Accumulate));
            const auto& r = got.record;
            if (got.out != native.out || r.pages != 64 || service.launches != !zero ||
                r.applied != apply || (apply ? r.realized_ns < r.delay_ns : r.realized_ns != 0))
                throw std::runtime_error("incorrect output or transfer accounting");
            std::cout << "{\"mode\":\"" << mode << "\",\"pages\":" << r.pages
                      << ",\"read_bytes\":" << got.accounting.in_range_intersection_bytes
                      << ",\"requests\":" << got.accounting.service_requests
                      << ",\"launches\":" << service.launches.load()
                      << ",\"queued_ns\":" << service.queued_ns.load()
                      << ",\"delay_ns\":" << r.delay_ns << ",\"applied\":" << r.applied
                      << ",\"realized_ns\":" << r.realized_ns
                      << ",\"equal\":true}" << std::endl;
        }
    }
    ck(cuCtxDestroy(context), "destroy");
    return 0;
}

} // namespace

int main(int argc, char** argv)
{
    const bool waits = argc == 2 && std::string(argv[1]) == "--wait";
    const bool asks = argc == 2 && std::string(argv[1]) == "--ask";
    if (argc != 1 && !waits && !asks) {
        if (argc != 3 || std::string(argv[1]) != "--client") return 2;
        try {
            return client(argv[2]);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "%s\n", e.what());
            return 1;
        }
    }
    char path[] = "/tmp/hbfsim-shared-XXXXXX";
    const int file = mkstemp(path);
    if (file < 0) return 1;
    close(file);
    setenv("HBFSIM_SHARED_POOL", path, 1);
    if (asks) {
        int result = 1;
        try {
            result = run_ask(path);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "%s\n", e.what());
        }
        unlink(path);
        return result;
    }
    int pair[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, pair)) return 1;
    const auto pid = fork();
    if (pid < 0) return 1;
    close(pair[pid == 0]);
    int result = 1;
    try {
        result = waits ? run_wait(pair[pid != 0]) : run(pair[pid != 0], pid == 0);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
    }
    close(pair[pid != 0]);
    if (!pid) _exit(result);
    int status = 0;
    unlink(path);
    if (waitpid(pid, &status, 0) != pid || !WIFEXITED(status) || WEXITSTATUS(status) != result)
        return 1;
    return result;
}
