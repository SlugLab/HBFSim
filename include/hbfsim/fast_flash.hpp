#pragma once

// Flash effects on the FAST path (HBFSIM_FAST_FLASH=1), read by the first
// touch of each page (src/ptxpass_hbf/transform.cpp, flash_claim). Off by
// default: nothing of it is emitted.
//
// The default FAST model gives every page the pool's read latency plus one
// pool-wide bandwidth queue. With this option a claim at time t takes
//   sense   the page's own array-read time (page_latency_ns: read retries, or
//           the latencies MQSim computed), else the pool's
//   busy    if the page's unit (a bank, or the banks of one die) is inside a
//           program window, the rest of the window, at most busy_cap_ns
//   queue   the bank's earlier reads: start = max(t + busy, bank tail)
//   bus     the page then leaves on its channel's data bus, one page at a
//           time; the bank is free again when its page has left (MQSim's
//           rule for a chip)
// and the page is ready when it has left the bus, never before its slot on
// the pool's bandwidth queue (the consume-point wait keeps that queue). Banks
// are (page >> stripe_shift) & bank_mask, page being the index in the
// page-state hull; a bank's channel is bank & (channels - 1).
//
// The bus tail of a channel is kept in claim order. That is the order in which
// array reads end only for reads that found their bank idle, so only those
// queue for the bus. A read that waited for its bank, for a program window or
// for a retry ends later and pays its own transfer: the reads before it left
// the bus one by one, which already spaces the reads that follow them. On
// recorded request streams it places the last page close to where MQSim does;
// without the bus the last page comes out too early.
//
// Program windows: The program window of unit u is open while
//   (t + u * busy_stride_ns) mod 2^busy_period_log2 < busy_ns.
// With lead_ns set, the page's read is taken to have been issued that long
// before the claim (a prefetch of the same reads): the queues see the same
// reads, and the claimer waits only for what is left. The transfer has then
// moved with the read, so the runtime takes the pool's bandwidth queue out.
// With trace on, the claim stores its time and the page's ready time
// (%globaltimer ns) in the trace array, for example to replay the same
// request stream through MQSim.
//
// Each queue takes an atomic maximum and an atomic add per claim and no retry
// loop. The computed stall (HBFSIM_FAST_CONSUME=slack) claims at
// t + the thread's stall and has no bandwidth queue in the kernel; the
// consume-point wait (HBFSIM_FAST_CONSUME=wait) claims in real time.

#include <cstddef>
#include <cstdint>

namespace hbfsim::fast_flash {

inline constexpr std::uint32_t kMaxBanks = 1U << 14;
inline constexpr std::uint64_t kFlagBusy = 1ULL << 16;
inline constexpr std::uint64_t kFlagQueue = 1ULL << 17;
inline constexpr std::uint64_t kFlagTrace = 1ULL << 18;
inline constexpr std::uint64_t kFlagActive = 1ULL << 19;
inline constexpr std::uint64_t kFlagBus = 1ULL << 20;
inline constexpr std::uint32_t kMaxChannels = 32;
inline constexpr std::uint32_t kLaunchRing = 4096;
inline constexpr std::uint32_t kSpanRing = 1U << 16;
// Bus tails count eighths of a nanosecond of %globaltimer (64 bits last
// until 2043), so a page transfer below 100 ns keeps its fraction.
inline constexpr std::uint32_t kBusTimeShift = 3;

struct alignas(64) State {
    // bits 0-7 stripe shift, 8-15 log2(banks per unit), 16-20 flags, 24-31
    // channels - 1, 32-63 bank mask; 0: the option has no effect.
    std::uint64_t word;
    std::uint64_t page_latency;    // device address of uint32[hull pages], ns; 0 none
    std::uint64_t busy_period_mask;
    std::uint64_t busy_stride_ns;
    std::uint64_t busy_ns;
    std::uint64_t busy_cap_ns;
    std::uint64_t trace;           // device address of uint64[2 * hull pages]; 0 none
    std::uint64_t bus_transfer;    // one page on its channel, eighths of a ns
    std::uint64_t tail[kMaxBanks]; // %globaltimer ns at which each bank is free
    std::uint64_t bus[kMaxChannels];
    // {first entry, end} of the launches that settled while the option was
    // on (%globaltimer ns), by launch number (Totals::launches) modulo the
    // ring: the time a kernel held the GPU, waits included.
    std::uint64_t launch[kLaunchRing][2];
    std::uint64_t lead_ns;         // reads were issued this long before the claim
    // The same span for kernels with the in-kernel wait, which have no settle
    // step: {epoch, first entry, last exit, unused} by launch epoch modulo the
    // ring. Kernels that read no HBF leave holes; the host closes them.
    std::uint64_t span[kSpanRing][4];
};
static_assert(offsetof(State, tail) == 64);

struct Config {
    std::uint32_t banks{0};            // power of two; 0: no bank queue
    std::uint32_t stripe_shift{0};     // log2(consecutive pages on one bank)
    std::uint32_t channels{0};         // power of two; 0: no bus behind the banks
    std::uint32_t unit_shift{0};       // log2(banks that share a program window)
    std::uint32_t busy_period_log2{0}; // 0: no program windows
    std::uint64_t busy_ns{0};
    std::uint64_t busy_cap_ns{0};      // 0: wait for the whole window
    std::uint64_t busy_stride_ns{0};
    std::uint64_t lead_ns{0};
};

constexpr bool valid(const Config& c) noexcept
{
    const bool banks = c.banks <= kMaxBanks && (c.banks & (c.banks - 1)) == 0;
    const bool busy = c.busy_period_log2 == 0 ||
                      (c.busy_period_log2 < 48 && c.banks != 0 && c.busy_ns != 0 &&
                       c.busy_ns < (1ULL << c.busy_period_log2));
    const bool bus = c.channels <= kMaxChannels && (c.channels & (c.channels - 1)) == 0 &&
                     c.channels <= c.banks;
    return banks && busy && bus && c.stripe_shift < 32 && c.unit_shift < 15;
}

// The host image of a configuration without the tails. pool_transfer_ps: one
// page at the bandwidth of the whole pool; a channel has 1 / channels of it.
constexpr void fill(State& s, const Config& c, std::uint64_t page_latency, std::uint64_t trace,
                    std::uint64_t pool_transfer_ps = 0) noexcept
{
    const bool busy = c.busy_period_log2 != 0;
    const std::uint64_t mask = c.banks == 0 ? 0 : c.banks - 1;
    s.word = c.banks == 0 && page_latency == 0 && trace == 0
                 ? 0
                 : kFlagActive | (busy ? kFlagBusy : 0) | (c.banks != 0 ? kFlagQueue : 0) |
                       (trace != 0 ? kFlagTrace : 0) | (c.channels != 0 ? kFlagBus : 0) | c.stripe_shift |
                       (static_cast<std::uint64_t>(c.channels == 0 ? 0 : c.channels - 1) << 24) |
                       (static_cast<std::uint64_t>(c.unit_shift) << 8) | (mask << 32);
    s.page_latency = page_latency;
    s.busy_period_mask = busy ? (1ULL << c.busy_period_log2) - 1 : 0;
    s.busy_stride_ns = c.busy_stride_ns;
    s.busy_ns = c.busy_ns;
    s.busy_cap_ns = c.busy_cap_ns == 0 ? ~0ULL : c.busy_cap_ns;
    s.trace = trace;
    s.lead_ns = c.lead_ns;
    s.bus_transfer = ((pool_transfer_ps * c.channels << kBusTimeShift) + 500) / 1000;
}

// The claim's arithmetic, as flash_claim emits it (host tests and replay).
constexpr std::uint64_t bank_of(const State& s, std::uint64_t page) noexcept
{
    return (page >> (s.word & 0xff)) & (s.word >> 32);
}
constexpr std::uint64_t busy_wait(const State& s, std::uint64_t bank, std::uint64_t t) noexcept
{
    if ((s.word & kFlagBusy) == 0) return 0;
    const auto unit = bank >> ((s.word >> 8) & 0xff);
    const auto phase = (t + unit * s.busy_stride_ns) & s.busy_period_mask;
    if (phase >= s.busy_ns) return 0;
    const auto rest = s.busy_ns - phase;
    return rest < s.busy_cap_ns ? rest : s.busy_cap_ns;
}
// nominal: the pool's read latency; sense: the page's own.
constexpr std::uint64_t claim(State& s, std::uint64_t page, std::uint64_t t, std::uint64_t sense,
                              std::uint64_t nominal) noexcept
{
    const auto bank = bank_of(s, page);
    auto start = t + busy_wait(s, bank, t);
    if ((s.word & kFlagQueue) != 0) {
        start = s.tail[bank] > start ? s.tail[bank] : start;
        s.tail[bank] = start + sense;
    }
    auto done = start + sense;
    if ((s.word & kFlagBus) != 0) {
        const auto ended = done << kBusTimeShift;
        auto left = ended + s.bus_transfer;
        if (done - t <= nominal) {
            auto& bus = s.bus[bank & ((s.word >> 24) & 0xff)];
            left = bus = (bus > ended ? bus : ended) + s.bus_transfer;
        }
        done = (left + (1U << kBusTimeShift) - 1) >> kBusTimeShift;
        s.tail[bank] = s.tail[bank] > done ? s.tail[bank] : done;
    }
    return t + (done - t > s.lead_ns ? done - t - s.lead_ns : 1);
}

inline bool enabled(const char* value) noexcept
{
    return value != nullptr && value[0] == '1' && value[1] == 0;
}

}  // namespace hbfsim::fast_flash
