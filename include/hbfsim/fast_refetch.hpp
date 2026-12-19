#pragma once
// Re-fetch option of FAST settle mode, host side (HBFSIM_FAST_REFETCH=measure).
//
// Some kernels read a page from DRAM more than once in one launch (tile
// orders that revisit weight rows after the L2 evicted them); the settle
// bandwidth term charges each claimed page once. With the option on, the
// PTX pass records the block that claims each page and flags a launch in
// which another block reads a claimed page; for such a launch the settle
// step charges max(P, measured weight bytes / page bytes) pages, where the
// measured bytes come from a table of the native kernel's DRAM read bytes
// per (entry name, grid) signature. A launch whose every page was read by
// one block keeps P without a measurement. The table is written offline
// from an Nsight Compute run of the native application
// (scripts/refetch_table.py); signatures a multi-block launch
// did not find are listed in fast-settle-report.json ("refetch_missing")
// for the next offline pass. docs/perf/fast-timing-modes.md has the rule.
#include <hbfsim/fast_settle.hpp>

#include <json.hpp>

#include <fstream>
#include <sstream>
#include <string>
#include <string_view>

namespace hbfsim::fast_refetch {

// A range refresh can enable measurement without growing the page span.
struct Storage {
    std::uint64_t pages{};
    bool owners{};

    bool fits(std::uint64_t count, bool measure) const
    {
        return count <= pages && (!measure || owners);
    }
};

inline bool enabled(const char* value)
{
    return value != nullptr && std::string_view{value} == "measure";
}

// Table JSON: {"entries": [{"kernel": name, "grid": [x, y, z],
// "dram_read_bytes": n, "non_weight_bytes": m (optional, default 0)}]}.
// Returns "" on success, else the reason.
inline std::string load_table(const std::string& path, fast_settle::RefetchTable& table)
{
    try {
        std::ifstream in(path);
        if (!in) return "refetch_table_unreadable";
        const auto doc = nlohmann::json::parse(in);
        fast_settle::RefetchTable t{};
        t.enabled = 1;
        for (const auto& e : doc.at("entries")) {
            const auto name = e.at("kernel").get<std::string>();
            const auto& grid = e.at("grid");
            if (!fast_settle::refetch_insert(
                    t, fast_settle::refetch_kernel_hash(name.c_str()), grid.at(0).get<std::uint32_t>(),
                    grid.at(1).get<std::uint32_t>(), grid.at(2).get<std::uint32_t>(),
                    e.at("dram_read_bytes").get<std::uint64_t>(),
                    e.value("non_weight_bytes", std::uint64_t{0}))) {
                return "refetch_table_full";
            }
        }
        table = t;
        return "";
    } catch (...) {
        return "refetch_table_invalid";
    }
}

// Signatures (hash of the entry name, grid) a multi-block launch did not
// find; the offline script maps hashes back to names through the pass
// manifests.
inline std::string missing_json(const fast_settle::RefetchTable& t)
{
    std::ostringstream out;
    out << "[";
    const auto n = t.missing_count < fast_settle::kRefetchMissing ? t.missing_count
                                                                   : fast_settle::kRefetchMissing;
    for (std::uint32_t i = 0; i < n; ++i) {
        const auto& m = t.missing[i];
        out << (i ? ", " : "") << "{\"kernel_hash\": " << m.hash << ", \"grid\": [" << m.grid_x << ", "
            << m.grid_y << ", " << m.grid_z << "]}";
    }
    out << "]";
    return out.str();
}

}  // namespace hbfsim::fast_refetch
