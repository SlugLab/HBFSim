#pragma once

// Read-latency provider of FAST settle mode (include/hbfsim/fast_settle.hpp).
//
// The thread that first reads a page in a launch (it finds the page's state
// word older than the launch and claims it) looks the page's latency up in a
// small table and adds it to an accumulator kept in one register. At the end
// of the kernel each warp reduces its threads' accumulators (largest), the
// launch keeps the largest warp value, and the settling thread charges
//   max(largest warp latency x waves, bandwidth term, link term)
// (fast_settle::settle_delay_latency_ns) instead of
//   longest warp chain x waves x one fixed page service.
//
// Accumulator: chain (bits 40-63, first touches in program order) | latency
// (bits 0-39, nanoseconds, scaled by time_scale). A first touch adds one
// table entry, entry(service) = 1 << 40 | service, so one add updates both.
//
// Table: two buffers of kMaxClasses entries and a 64-bit selector, inside the
// settle area (fast_settle::Area::latency). A page's class is
//   (page index in the page-state hull >> class_shift) & (classes - 1),
// with classes a power of two <= kMaxClasses; class_shift 0 and 2 classes
// alternate the classes page by page, a larger shift groups consecutive pages
// (for example the pages of one channel or die when the profile stripes them).
// Selector: bit 0 the active buffer, bits 8-15 classes - 1, bits 16-23
// class_shift, bits 32-63 the update epoch.
//
// Providers:
//   Fixed  one class whose entry is the pool's page service
//          (arch::pool_service with the profile's read latency): the delay
//          equals the old count x page-service rule exactly.
//   Model  classes whose entries the host computes from per-class read
//          latencies and refreshes while kernels run: a static table, a
//          schedule (steps every period), a thermal level (the eq3 thermal
//          observer's derating thresholds applied to a temperature the host
//          reads, one latency multiplier per level), or any external model
//          through hbfsim_fast_latency_publish (include/hbfsim/api.h).
//
// Update protocol (Publisher): the host writes the buffer the current
// selector does not name, then the selector (one aligned 64-bit store). Each
// launch reads the selector once at entry (__hbfsim_settle_enter) and uses
// that buffer for the whole launch, so a launch never sees a half-written
// table. A launch that is still running two publishes later reads the
// overwritten buffer for its remaining first touches, i.e. latencies of the
// time of those touches.

#include <hbfsim/arch_pool.hpp>

#include <cstddef>
#include <cstdint>

#if !defined(__CUDACC_RTC__) && !defined(__CUDA_ARCH__)
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>
#endif

#if defined(__CUDACC__)
#define HBFSIM_LATENCY_HD __host__ __device__
#else
#define HBFSIM_LATENCY_HD
#endif

namespace hbfsim::fast_latency {

inline constexpr std::uint32_t kChainShift = 40;
inline constexpr std::uint64_t kLatencyMask = (1ULL << kChainShift) - 1;
inline constexpr std::uint32_t kMaxClasses = 256;
inline constexpr std::uint32_t kMaxClassShift = 31;

enum class Provider : std::uint32_t { Fixed = 0, Model = 1 };
enum class Source : std::uint32_t { Static = 0, Schedule = 1, Thermal = 2, Api = 3 };

HBFSIM_LATENCY_HD constexpr std::uint64_t entry(std::uint64_t service_ns) noexcept
{
    return (1ULL << kChainShift) | (service_ns > kLatencyMask ? kLatencyMask : service_ns);
}
HBFSIM_LATENCY_HD constexpr std::uint64_t latency_of(std::uint64_t acc) noexcept
{
    return acc & kLatencyMask;
}
HBFSIM_LATENCY_HD constexpr std::uint64_t chain_of(std::uint64_t acc) noexcept
{
    return acc >> kChainShift;
}
HBFSIM_LATENCY_HD constexpr bool valid_classes(std::uint64_t classes) noexcept
{
    return classes != 0 && classes <= kMaxClasses && (classes & (classes - 1)) == 0;
}
HBFSIM_LATENCY_HD constexpr std::uint64_t make_selector(std::uint64_t epoch, std::uint32_t buffer,
                                                       std::uint32_t shift,
                                                       std::uint32_t classes) noexcept
{
    return (epoch << 32) | (static_cast<std::uint64_t>(shift & 0xffU) << 16) |
           (static_cast<std::uint64_t>((classes - 1) & 0xffU) << 8) | (buffer & 1U);
}
HBFSIM_LATENCY_HD constexpr std::uint64_t epoch_of_selector(std::uint64_t selector) noexcept
{
    return selector >> 32;
}
HBFSIM_LATENCY_HD constexpr std::uint32_t buffer_of_selector(std::uint64_t selector) noexcept
{
    return static_cast<std::uint32_t>(selector & 1U);
}
// The per-launch class word the device keeps in a register:
// bit 16 buffer, bits 8-15 class shift, bits 0-7 classes - 1.
HBFSIM_LATENCY_HD constexpr std::uint32_t class_word(std::uint64_t selector) noexcept
{
    return (buffer_of_selector(selector) << 16) |
           (static_cast<std::uint32_t>((selector >> 16) & 0xffU) << 8) |
           static_cast<std::uint32_t>((selector >> 8) & 0xffU);
}
HBFSIM_LATENCY_HD constexpr std::uint32_t class_of(std::uint64_t page, std::uint32_t word) noexcept
{
    return static_cast<std::uint32_t>(page >> ((word >> 8) & 0xffU)) & (word & 0xffU);
}
HBFSIM_LATENCY_HD constexpr std::uint32_t entry_index(std::uint64_t page, std::uint32_t word) noexcept
{
    return ((word >> 16) & 1U) * kMaxClasses + class_of(page, word);
}

struct alignas(64) Tables {
    std::uint64_t selector;   // 0 = never published (the settle area traps)
    std::uint32_t provider;   // Provider
    std::uint32_t source;     // Source (Model only)
    std::uint64_t reserved0[6];
    std::uint64_t entries[2][kMaxClasses];
    std::uint64_t updates;    // publishes so far
    std::uint64_t smallest[2];  // per buffer: the smallest entry's latency
    std::uint64_t reserved1[5];
};
static_assert(sizeof(Tables) == 64 + 2 * kMaxClasses * 8 + 64);
// Byte offset of a table entry inside Tables, as the PTX pass emits it.
inline constexpr std::uint64_t kEntriesOffset = 64;

#if !defined(__CUDACC_RTC__) && !defined(__CUDA_ARCH__)

inline std::uint64_t sat_mul(std::uint64_t a, std::uint64_t b) noexcept
{
    return b != 0 && a > UINT64_MAX / b ? UINT64_MAX : a * b;
}

// One entry per class: the page service of the pool with that class's read
// latency (max(tR, page transfer) + link terms), times time_scale.
inline std::vector<std::uint64_t> service_entries(const arch::PoolParams& pool,
                                                  std::uint32_t time_scale,
                                                  const std::vector<std::uint64_t>& read_latency_ns)
{
    std::vector<std::uint64_t> out;
    out.reserve(read_latency_ns.size());
    for (const auto latency : read_latency_ns) {
        auto params = pool;
        params.read_latency_ns = latency;
        const auto service = arch::pool_service(params, params.page_bytes, 0);
        if (!service.valid) {
            throw std::invalid_argument("read latency class gives no valid page service");
        }
        out.push_back(entry(sat_mul(service.service_ns, time_scale)));
    }
    return out;
}

inline std::vector<std::uint64_t> fixed_entries(const arch::PoolParams& pool,
                                                std::uint32_t time_scale)
{
    return service_entries(pool, time_scale, {pool.read_latency_ns});
}

// Where the publisher's bytes go: device memory in the runtime, a byte image
// in tests. Offsets are relative to the start of Tables.
struct TableWriter {
    virtual ~TableWriter() = default;
    virtual bool write(std::size_t offset, const void* data, std::size_t bytes) = 0;
};

// The host side of the double-buffer protocol. Not thread-safe: one
// publisher per table, called from one thread at a time.
class Publisher {
public:
    // entries: one per class (classes a power of two <= kMaxClasses);
    // class_shift <= kMaxClassShift. Returns false and writes nothing for an
    // invalid table; returns false and keeps the old selector when a write
    // fails.
    bool publish(TableWriter& writer, const std::vector<std::uint64_t>& entries,
                 std::uint32_t class_shift)
    {
        if (!valid_classes(entries.size()) || class_shift > kMaxClassShift) {
            return false;
        }
        const std::uint32_t next = selector_ == 0 ? 0U : 1U - buffer_of_selector(selector_);
        const auto selector = make_selector(epoch_of_selector(selector_) + 1, next, class_shift,
                                            static_cast<std::uint32_t>(entries.size()));
        const auto updates = updates_ + 1;
        std::uint64_t smallest = kLatencyMask;
        for (const auto value : entries) smallest = latency_of(value) < smallest ? latency_of(value) : smallest;
        if (!writer.write(kEntriesOffset + next * kMaxClasses * sizeof(std::uint64_t),
                          entries.data(), entries.size() * sizeof(std::uint64_t)) ||
            !writer.write(offsetof(Tables, smallest) + next * sizeof(smallest), &smallest, sizeof(smallest)) ||
            !writer.write(offsetof(Tables, updates), &updates, sizeof(updates)) ||
            !writer.write(offsetof(Tables, selector), &selector, sizeof(selector))) {
            return false;
        }
        selector_ = selector;
        updates_ = updates;
        return true;
    }
    std::uint64_t selector() const noexcept { return selector_; }
    std::uint64_t updates() const noexcept { return updates_; }

private:
    std::uint64_t selector_{0};
    std::uint64_t updates_{0};
};

// Steps of per-class read latencies; step i holds from i x period_ns. After
// the last step the schedule repeats from the first (repeat) or holds.
struct ScheduleSource {
    std::uint64_t period_ns{0};
    std::vector<std::vector<std::uint64_t>> steps;
    bool repeat{true};
    const std::vector<std::uint64_t>& at(std::uint64_t elapsed_ns) const
    {
        if (steps.empty() || period_ns == 0) {
            throw std::logic_error("schedule without steps or period");
        }
        auto index = elapsed_ns / period_ns;
        index = repeat ? index % steps.size()
                       : (index < steps.size() ? index : steps.size() - 1);
        return steps[index];
    }
};

// Derating level of a temperature, as the eq3 thermal observer advises it
// (0 below light_k, 1 from light_k, 2 from severe_k, 3 from shutdown_k), and
// per-class read latencies scaled by that level's multiplier.
struct ThermalLevelSource {
    std::vector<std::uint64_t> read_latency_ns;
    double light_k{0};
    double severe_k{0};
    double shutdown_k{0};
    std::array<double, 4> multiplier{1.0, 1.0, 1.0, 1.0};
    unsigned level(double temperature_k) const noexcept
    {
        return temperature_k >= shutdown_k ? 3U
               : temperature_k >= severe_k ? 2U
               : temperature_k >= light_k  ? 1U
                                           : 0U;
    }
    std::vector<std::uint64_t> at(double temperature_k) const
    {
        const auto m = multiplier[level(temperature_k)];
        std::vector<std::uint64_t> out;
        out.reserve(read_latency_ns.size());
        for (const auto latency : read_latency_ns) {
            out.push_back(static_cast<std::uint64_t>(std::llround(static_cast<double>(latency) * m)));
        }
        return out;
    }
};

#endif

}  // namespace hbfsim::fast_latency
