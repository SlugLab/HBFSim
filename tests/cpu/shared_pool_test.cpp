#include "../../src/cuda_runtime/shared_pool.hpp"
#include <cstdio>

int main()
{
    using hbfsim::shared_pool::Queue;
    char path[] = "/tmp/hbfsim-queue-XXXXXX";
    const int fd = mkstemp(path);
    if (fd < 0) return 1;
    close(fd);
    // Two independent opens, two pages at 1 GB/s per request. Only
    // transfer, not the 25 ns round trip, occupies the shared link.
    Queue a(path, {4096, 4'096'000, 25}), b(path, {4096, 4'096'000, 25});
    if (a.reserve(100, 2) != 8192 || b.reserve(100, 2) != 16384 ||
        a.reserve(50000, 1) != 4096) return 1;
    try {
        Queue mismatch(path, {4096, 2'048'000, 25});
        return 1;
    } catch (const std::runtime_error&) {
        unlink(path);
    }
    return 0;
}
