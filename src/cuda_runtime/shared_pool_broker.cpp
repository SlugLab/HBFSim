#include "shared_pool_transport.hpp"

int main(int argc, char** argv)
{
    if (argc != 3 && (argc != 4 || std::strcmp(argv[3], "--trace"))) {
        std::fprintf(stderr, "usage: hbfsim_pool_broker SOCKET STATE_FILE [--trace]\n");
        return 2;
    }
    try {
        hbfsim::shared_pool::Broker broker(argv[1], argv[2], argc == 4);
        for (;;) broker.serve_one();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "HBFSim pool: %s\n", e.what());
        return 1;
    }
}
