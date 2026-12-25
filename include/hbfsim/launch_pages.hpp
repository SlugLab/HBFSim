// One service request per page and kernel launch for Comprehensive and Hybrid
// (HBFSIM_COMPREHENSIVE_MERGE=launch_page, docs/reference/hybrid.md).
//
// The first warp that touches a page in a launch owns the page: it sends the
// request and waits for it. Warps that touch the page meanwhile wait for the
// owner, later ones continue at once, as with Fast's per-launch pages.
// The table is device memory, set-associative and tagged with the launch, so it
// needs no clearing. A full set only costs a separate request.
#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#define HBFSIM_LAUNCH_PAGES_HD __host__ __device__
#else
#define HBFSIM_LAUNCH_PAGES_HD
#endif

namespace hbfsim::launch_pages {

inline constexpr std::uint64_t kMagic = 0x4842464c50414745ULL;
inline constexpr std::uint32_t kWays = 4;
inline constexpr std::uint64_t kDefaultSets = 1ULL << 18;  // 2^20 pages, 16 MiB

// Small requests need more entries for the same bytes: at 64 bytes 256 MiB.
constexpr std::uint64_t sets_for(std::uint32_t request_bytes)
{
    std::uint64_t sets = kDefaultSets;
    for (std::uint32_t bytes = request_bytes < 256 ? 256 : request_bytes; bytes < 4096; bytes *= 2) sets *= 2;
    return sets;
}

struct Entry {
    std::uint64_t owner;  // tag of the launch and page that use the entry
    std::uint64_t done;   // equal to the tag once the owner's request has finished
};

struct alignas(64) Table {
    std::uint64_t magic;  // 0: merging is off
    std::uint64_t entries;
    std::uint64_t sets;  // power of two
    std::uint64_t reserved[5];
};
static_assert(sizeof(Entry) == 16 && sizeof(Table) == 64);

inline constexpr std::uint32_t kPageBits = 28;
inline constexpr std::uint32_t kRangeBits = 12;
inline constexpr std::uint32_t kLaunchBits = 23;
inline constexpr std::uint64_t kLaunchMask = ((1ULL << kLaunchBits) - 1) << (kPageBits + kRangeBits);

// 0 when the page or range does not fit; such an access is never merged.
HBFSIM_LAUNCH_PAGES_HD constexpr std::uint64_t tag(std::uint64_t launch, std::uint32_t range,
                                                   std::uint64_t page)
{
    if ((page >> kPageBits) != 0 || (range >> kRangeBits) != 0) return 0;
    return (1ULL << 63) | ((launch & ((1ULL << kLaunchBits) - 1)) << (kPageBits + kRangeBits)) |
           (std::uint64_t{range} << kPageBits) | page;
}

HBFSIM_LAUNCH_PAGES_HD constexpr std::uint64_t set_of(std::uint64_t tag, std::uint64_t sets)
{
    // Consecutive pages visit every set once before wrapping. Offset each
    // range so equal page numbers in different ranges do not all collide.
    const auto page = tag & ((1ULL << kPageBits) - 1);
    const auto range = (tag >> kPageBits) & ((1ULL << kRangeBits) - 1);
    return (page + range * 0x9e3779b9ULL) & (sets - 1);
}

enum class Role : std::uint32_t { Owner, Follower, Separate };
struct Claim {
    Role role;
    Entry* entry;
};

// Ops: load(p), compare_exchange(p, expected&, desired) (may fail spuriously).
// All warps of a launch walk a set in the same order and an entry never
// returns to an older launch, so one tag gets at most one owner per launch.
template <class Ops>
HBFSIM_LAUNCH_PAGES_HD Claim claim(Ops& ops, const Table& table, std::uint64_t key)
{
    if (key == 0) return {Role::Separate, nullptr};
    auto* set = reinterpret_cast<Entry*>(static_cast<std::uintptr_t>(table.entries)) +
                set_of(key, table.sets) * kWays;
    for (std::uint32_t way = 0; way < kWays; ++way) {
        auto seen = ops.load(&set[way].owner);
        for (;;) {
            if (seen == key) return {Role::Follower, &set[way]};
            if (seen != 0 && (seen & kLaunchMask) == (key & kLaunchMask)) break;
            if (ops.compare_exchange(&set[way].owner, seen, key)) return {Role::Owner, &set[way]};
        }
    }
    return {Role::Separate, nullptr};
}

enum class Progress : std::uint32_t { Wait, Done, Lost };

// What a follower sees. Lost: a launch on another stream took the entry over;
// the follower then sends its own request.
template <class Ops>
HBFSIM_LAUNCH_PAGES_HD Progress progress(Ops& ops, const Entry* entry, std::uint64_t key)
{
    if (ops.load(&entry->done) == key) return Progress::Done;
    return ops.load(&entry->owner) == key ? Progress::Wait : Progress::Lost;
}

}  // namespace hbfsim::launch_pages
