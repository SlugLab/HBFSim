// Runs transform_tma on one kernel and writes the transformed PTX to a file,
// so tests/integration/test_tma_ptxpass.py can assemble it with ptxas.
// Usage: ptx_tma_transform_driver <input.ptx> <kernel> <output.ptx>
// Prints "rewritten <n>" and "rejection <reason>" on stdout.

#include "tma_transform.hpp"

#include <exception>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>

int main(int argc, char** argv)
{
    if (argc != 4) {
        std::cerr << "usage: ptx_tma_transform_driver <input.ptx> <kernel> "
                     "<output.ptx>\n";
        return 64;
    }
    try {
        std::ifstream input(argv[1]);
        if (!input.good()) {
            std::cerr << "cannot read " << argv[1] << '\n';
            return 66;
        }
        const std::string ptx{std::istreambuf_iterator<char>(input), {}};
        const auto result = hbfsim::ptx::transform_tma(ptx, argv[2]);
        std::ofstream output(argv[3]);
        output << result.output_ptx;
        std::cout << "rewritten " << result.rewritten_instructions << '\n'
                  << "rejection " << result.rejection_reason << '\n'
                  << "modified " << (result.modified ? 1 : 0) << '\n';
        return output.good() ? 0 : 74;
    } catch (const std::exception& error) {
        std::cerr << "ptx_tma_transform_driver: " << error.what() << '\n';
        return 70;
    }
}
