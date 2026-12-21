#include "../../src/cuda_runtime/shared_pool_transport.hpp"
#include <cstdio>
#include <thread>

int main()
{
    using namespace hbfsim::shared_pool;
    char dir[] = "/tmp/hbfsim-relay-XXXXXX";
    if (!mkdtemp(dir)) return 1;
    const auto sock = std::string(dir) + "/endpoint", state = std::string(dir) + "/state";
    setenv("HBFSIM_SHARED_POOL_TRANSPORT", "unix", 1);
    const Link link{4096, 3'906'250'000, 100};
    // A missing forward must never silently create an independent queue.
    try {
        Client missing(sock.c_str(), link);
        return 1;
    } catch (const std::runtime_error&) {}
    {
        Broker broker(sock.c_str(), state.c_str());
        std::jthread server([&] { for (int i = 0; i < 3; ++i) broker.serve_one(); });
        Client a(sock.c_str(), link), b(sock.c_str(), link);
        Client mismatch(sock.c_str(), {4096, 4'096'000, 100});
        const auto first = a.reserve_launch(0, 64);
        const auto second = b.reserve_launch(0, 64);
        const auto bad = mismatch.reserve_launch(0, 64);
        if (first != 250'000'000 || second <= first || second > 2 * first || bad != 0)
            return 1;
    }
    // A silent peer must not leave a GPU waiting indefinitely.
    int pair[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, pair)) return 1;
    wire::Reply reply{};
    if (wire::exchange(pair[0], reply, false,
                       wire::Clock::now() + std::chrono::milliseconds(10))) return 1;
    close(pair[0]);
    close(pair[1]);
    if (unlink(state.c_str()) || rmdir(dir)) return 1;
    std::puts("shared pool relay PASS");
}
