// Two independent CUDA processes use the same bandwidth budget. Fork before
// CUDA initialization so the test also runs on hosts with just one GPU.
#include "settle_live_fixture.hpp"
#include "../../src/cuda_runtime/shared_pool_service.hpp"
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
} // namespace

int main()
{
    char path[] = "/tmp/hbfsim-shared-XXXXXX";
    const int file = mkstemp(path);
    if (file < 0) return 1;
    close(file);
    setenv("HBFSIM_SHARED_POOL", path, 1);
    int pair[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, pair)) return 1;
    const auto pid = fork();
    if (pid < 0) return 1;
    close(pair[pid == 0]);
    int result = 1;
    try {
        result = run(pair[pid != 0], pid == 0);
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
