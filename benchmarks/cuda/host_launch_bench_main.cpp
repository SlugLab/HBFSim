// Driver of benchmarks/cuda/host_launch_bench.cu (see there).
#include <cstdlib>

extern "C" int hlb_run(long launches, long warmup);

int main(int argc, char** argv)
{
    const long launches = argc > 1 ? std::strtol(argv[1], nullptr, 10) : 20000;
    const long warmup = argc > 2 ? std::strtol(argv[2], nullptr, 10) : 200;
    return hlb_run(launches, warmup);
}
