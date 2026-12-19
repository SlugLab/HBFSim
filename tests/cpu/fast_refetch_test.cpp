// Re-fetch option, host side (include/hbfsim/fast_refetch.hpp): the switch
// HBFSIM_FAST_REFETCH=measure and the table of measured DRAM read bytes per
// (entry, grid) signature (HBFSIM_FAST_REFETCH_TABLE, written by
// scripts/refetch_table.py from an ncu run of the native
// application). The device side is tested in tests/gpu/settle_live_test.cpp.
#include <hbfsim/fast_refetch.hpp>

#include <cstdio>
#include <cstdlib>
#include <fstream>

#define CHECK(condition)                                                       \
    do {                                                                       \
        if (!(condition)) {                                                    \
            std::fprintf(stderr, "CHECK failed at line %d: %s\n", __LINE__,    \
                         #condition);                                          \
            std::exit(1);                                                      \
        }                                                                      \
    } while (false)

namespace fs = hbfsim::fast_settle;
namespace fr = hbfsim::fast_refetch;

int main()
{
    CHECK(!fr::enabled(nullptr));
    CHECK(!fr::enabled(""));
    CHECK(!fr::enabled("off"));
    CHECK(fr::enabled("measure"));
    // Enabling measurement needs an owner array even at unchanged page count.
    CHECK(fr::Storage{64}.fits(64, false));
    CHECK(!fr::Storage{64}.fits(64, true));
    CHECK((fr::Storage{64, true}.fits(64, true)));

    {
        std::ofstream("refetch-table-test.json") << R"({"schema": "hbfsim-refetch-table-v1",
          "entries": [
            {"kernel": "fused_moe_kernel", "grid": [768, 1, 1], "dram_read_bytes": 100681472, "non_weight_bytes": 18432},
            {"kernel": "k2", "grid": [10, 2, 1], "dram_read_bytes": 4096}
          ]})";
        fs::RefetchTable table{};
        CHECK(fr::load_table("refetch-table-test.json", table).empty());
        CHECK(table.enabled == 1);
        const auto* e = fs::refetch_find(table, fs::refetch_kernel_hash("fused_moe_kernel"), 768, 1, 1);
        CHECK(e != nullptr && e->dram_read_bytes == 100681472 && e->non_weight_bytes == 18432);
        const auto* f = fs::refetch_find(table, fs::refetch_kernel_hash("k2"), 10, 2, 1);
        CHECK(f != nullptr && f->non_weight_bytes == 0);
    }
    {
        std::ofstream("refetch-table-bad.json") << R"({"entries": [{"kernel": "x"}]})";
        fs::RefetchTable table{};
        CHECK(!fr::load_table("refetch-table-bad.json", table).empty());
        CHECK(!fr::load_table("does-not-exist.json", table).empty());
    }
    // Missing signatures as JSON (the report lists them for the offline pass).
    {
        fs::RefetchTable table{};
        table.missing_count = 1;
        table.missing[0] = {fs::refetch_kernel_hash("k3"), 4, 1, 1};
        const auto text = fr::missing_json(table);
        CHECK(text.find("\"grid\": [4, 1, 1]") != std::string::npos);
        CHECK(text.find(std::to_string(fs::refetch_kernel_hash("k3"))) != std::string::npos);
    }
    std::puts("fast_refetch: all checks passed");
    return 0;
}
