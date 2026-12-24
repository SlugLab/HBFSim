// CPU tests for include/hbfsim/arch_pool.hpp (architecture pools, per-pool
// tail reservations, HBM tag cache, per-launch charge filter, prefetch) and for
// the "pools" / "hbm_cache" / "charge_filter" profile keys.
//
// The device fast path calls the same header functions with device atomics;
// here they run with plain sequential operations (deterministic CAS-loop
// simulation) and with std::atomic_ref under real threads.

#include <hbfsim/arch_pool.hpp>
#include <hbfsim/profile.hpp>

#include "../../src/cuda_runtime/device/hbf_device.cuh"
#include "../../src/host_service/control_layout.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

namespace arch = hbfsim::arch;

int failures = 0;

void check(bool condition, std::string_view message)
{
    if (!condition) {
        std::cerr << "check failed: " << message << '\n';
        ++failures;
    }
}

// Sequential operations: what one device thread would do with no contention.
struct SeqOps {
    std::uint64_t load64(const std::uint64_t* p) const { return *p; }
    void store64(std::uint64_t* p, std::uint64_t v) const { *p = v; }
    bool cas64(std::uint64_t* p, std::uint64_t& expected,
               std::uint64_t desired) const
    {
        if (*p == expected) {
            *p = desired;
            return true;
        }
        expected = *p;
        return false;
    }
    void add64(std::uint64_t* p, std::uint64_t v) const { *p += v; }
    std::uint64_t fetch_add64(std::uint64_t* p, std::uint64_t v) const
    {
        const auto old = *p;
        *p += v;
        return old;
    }
    void fetch_max64(std::uint64_t* p, std::uint64_t v) const
    {
        *p = std::max(*p, v);
    }
    std::uint64_t fetch_or64(std::uint64_t* p, std::uint64_t v) const
    {
        const auto old = *p;
        *p |= v;
        return old;
    }
    std::uint64_t exchange64(std::uint64_t* p, std::uint64_t v) const
    {
        const auto old = *p;
        *p = v;
        return old;
    }
    void or64(std::uint64_t* p, std::uint64_t v) const { *p |= v; }
    void and64(std::uint64_t* p, std::uint64_t v) const { *p &= v; }
    std::uint32_t load32(const std::uint32_t* p) const { return *p; }
    void store32(std::uint32_t* p, std::uint32_t v) const { *p = v; }
    void lock(std::uint32_t* p) const
    {
        if (*p != 0) {
            std::cerr << "SeqOps: lock already held\n";
            std::abort();
        }
        *p = 1;
    }
    void unlock(std::uint32_t* p) const { *p = 0; }
};

// Simulates another thread reserving first: the first read-modify-write on
// the watched word observes an intervening reservation that moved the tail.
struct InterferingOps : SeqOps {
    std::uint64_t* watched{nullptr};
    std::uint64_t intervening_value{0};
    mutable bool fired{false};
    mutable int cas_calls{0};
    void interfere(std::uint64_t* p) const
    {
        if (!fired && p == watched) {
            fired = true;
            *p = intervening_value;
        }
    }
    bool cas64(std::uint64_t* p, std::uint64_t& expected,
               std::uint64_t desired) const
    {
        ++cas_calls;
        interfere(p);
        return SeqOps::cas64(p, expected, desired);
    }
    std::uint64_t fetch_add64(std::uint64_t* p, std::uint64_t v) const
    {
        interfere(p);
        return SeqOps::fetch_add64(p, v);
    }
    void fetch_max64(std::uint64_t* p, std::uint64_t v) const
    {
        interfere(p);
        SeqOps::fetch_max64(p, v);
    }
};

// Counts the compare-and-swap operations issued (a retry loop shows up here).
struct CountingOps : SeqOps {
    mutable std::uint64_t cas_calls{0};
    bool cas64(std::uint64_t* p, std::uint64_t& expected,
               std::uint64_t desired) const
    {
        ++cas_calls;
        return SeqOps::cas64(p, expected, desired);
    }
};

struct AtomicOps {
    std::uint64_t load64(const std::uint64_t* p) const
    {
        return std::atomic_ref<const std::uint64_t>(*p).load(
            std::memory_order_relaxed);
    }
    void store64(std::uint64_t* p, std::uint64_t v) const
    {
        std::atomic_ref<std::uint64_t>(*p).store(v, std::memory_order_relaxed);
    }
    bool cas64(std::uint64_t* p, std::uint64_t& expected,
               std::uint64_t desired) const
    {
        return std::atomic_ref<std::uint64_t>(*p).compare_exchange_weak(
            expected, desired, std::memory_order_relaxed,
            std::memory_order_relaxed);
    }
    void add64(std::uint64_t* p, std::uint64_t v) const
    {
        std::atomic_ref<std::uint64_t>(*p).fetch_add(v,
                                                    std::memory_order_relaxed);
    }
    std::uint64_t fetch_add64(std::uint64_t* p, std::uint64_t v) const
    {
        return std::atomic_ref<std::uint64_t>(*p).fetch_add(
            v, std::memory_order_relaxed);
    }
    void fetch_max64(std::uint64_t* p, std::uint64_t v) const
    {
        std::atomic_ref<std::uint64_t> word(*p);
        auto observed = word.load(std::memory_order_relaxed);
        while (observed < v &&
               !word.compare_exchange_weak(observed, v, std::memory_order_relaxed,
                                           std::memory_order_relaxed)) {
        }
    }
    std::uint64_t fetch_or64(std::uint64_t* p, std::uint64_t v) const
    {
        return std::atomic_ref<std::uint64_t>(*p).fetch_or(v, std::memory_order_relaxed);
    }
    std::uint64_t exchange64(std::uint64_t* p, std::uint64_t v) const
    {
        return std::atomic_ref<std::uint64_t>(*p).exchange(v, std::memory_order_relaxed);
    }
    void or64(std::uint64_t* p, std::uint64_t v) const { (void)fetch_or64(p, v); }
    void and64(std::uint64_t* p, std::uint64_t v) const
    {
        std::atomic_ref<std::uint64_t>(*p).fetch_and(v, std::memory_order_relaxed);
    }
    std::uint32_t load32(const std::uint32_t* p) const
    {
        return std::atomic_ref<const std::uint32_t>(*p).load(
            std::memory_order_relaxed);
    }
    void store32(std::uint32_t* p, std::uint32_t v) const
    {
        std::atomic_ref<std::uint32_t>(*p).store(v, std::memory_order_relaxed);
    }
    void lock(std::uint32_t* p) const
    {
        std::atomic_ref<std::uint32_t> word(*p);
        for (;;) {
            std::uint32_t expected = 0;
            if (word.compare_exchange_weak(expected, 1,
                                           std::memory_order_acquire,
                                           std::memory_order_relaxed)) {
                return;
            }
            std::this_thread::yield();
        }
    }
    void unlock(std::uint32_t* p) const
    {
        std::atomic_ref<std::uint32_t>(*p).store(0, std::memory_order_release);
    }
};

// A host buffer standing in for the device allocation: the table at the
// start, tag arrays after it, addresses absolute like device pointers.
struct HostImage {
    std::unique_ptr<std::byte[]> storage;
    std::byte* base{nullptr};
    arch::ArchPoolTable* table{nullptr};
};

HostImage host_image(const hbfsim::Profile& profile,
                     std::uint64_t generation = 7)
{
    const auto probe = hbfsim::make_arch_pool_image(profile, generation, 0);
    HostImage image;
    image.storage = std::make_unique<std::byte[]>(
        static_cast<std::size_t>(probe.allocation_bytes) + 64);
    auto raw = reinterpret_cast<std::uintptr_t>(image.storage.get());
    raw = (raw + 63U) & ~std::uintptr_t{63U};
    image.base = reinterpret_cast<std::byte*>(raw);
    std::memset(image.base, 0, static_cast<std::size_t>(probe.allocation_bytes));
    const auto built = hbfsim::make_arch_pool_image(profile, generation, raw);
    std::memcpy(image.base, &built.table, sizeof(built.table));
    image.table = reinterpret_cast<arch::ArchPoolTable*>(image.base);
    return image;
}

// tR 1000 ns, 100 ns media transfer per 16 KiB page per stack, link 50 ns per
// page plus 400 ns round trip. Chosen so every expected time below is exact.
// Pool bandwidth is the whole pool; each stack gets bandwidth / stacks.
arch::PoolParams linked_pool_params(std::uint32_t stacks)
{
    arch::PoolParams p{};
    p.read_latency_ns = 1000;
    p.program_latency_ns = 5000;
    p.bandwidth_bytes_per_s = 163'840'000'000ULL * stacks;  // 16384 B / 100 ns per stack
    p.link_rtt_ns = 400;
    p.link_bandwidth_bytes_per_s = 327'680'000'000ULL;   // 16384 B / 50 ns
    p.stacks = stacks;
    p.page_bytes = 16384;
    p.kind = static_cast<std::uint32_t>(arch::PoolKind::LinkRemote);
    p.flags = arch::kPoolPresent | arch::kPoolHasLink;
    p.id = 0;
    return p;
}

hbfsim::Profile base_profile()
{
    return hbfsim::load_profile("configs/profiles/nominal.json");
}

hbfsim::PoolProfile hbf_pool(std::uint32_t id)
{
    hbfsim::PoolProfile pool{};
    pool.id = id;
    pool.kind = arch::PoolKind::Hbf;
    pool.read_latency_ns = 1000;
    pool.program_latency_ns = 5000;
    pool.bandwidth_bytes_per_s = 2 * 163'840'000'000ULL;  // 100 ns per page per stack
    pool.stacks = 2;
    pool.page_bytes = 16384;
    pool.capacity_bytes = 1ULL << 30;
    pool.hbm_cached = true;
    return pool;
}

std::filesystem::path write_profile(std::string_view document,
                                    std::string_view suffix)
{
    const auto path = std::filesystem::temp_directory_path() /
                      ("hbfsim-arch-pool-" + std::string(suffix) + ".json");
    std::ofstream output(path);
    output << document;
    output.close();
    return path;
}

std::string pooled_document(std::string_view pools, std::string_view tail = "")
{
    // nominal.json fields, plus the new keys under test.
    std::string document = R"JSON({
  "name": "arch-test",
  "capacity_bytes": 1099511627776,
  "page_bytes": 16384,
  "read_latency_ns": 10000,
  "program_latency_ns": 100000,
  "channels": 32,
  "dies_per_channel": 8,
  "planes_per_die": 4,
  "pages_per_block": 256,
  "channel_width_bits": 8,
  "channel_transfer_rate_mtps": 1600,
  "queue_depth": 128,
  "aggregate_bandwidth_bytes_per_s": 512000000000,
  "hbm_cache_bytes": 8589934592,
  "reference_sample_rate": 0.01,
  "reference_warmup_requests": 1024,
  "time_scale": 1,
  "timing_tolerance_ns": 1000,
  "pools": )JSON";
    document += pools;
    document += tail;
    document += "\n}\n";
    return document;
}

constexpr std::string_view kOnePool = R"JSON([
    {"id": 3, "kind": "link_remote", "read_latency_ns": 20000,
     "bandwidth_bytes_per_s": 384000000000, "stacks": 4,
     "link": {"rtt_ns": 1500, "bandwidth_bytes_per_s": 64000000000,
              "shared_with_native": true}}
  ])JSON";

template <typename Function>
void check_profile_error(Function&& function, std::string_view expected)
{
    try {
        function();
    } catch (const hbfsim::ProfileError& error) {
        if (std::string_view(error.what()) != expected) {
            std::cerr << "  got: " << error.what() << '\n';
        }
        check(std::string_view(error.what()) == expected,
              std::string("ProfileError message: ").append(expected));
        return;
    }
    check(false, std::string("expected ProfileError: ").append(expected));
}

void check_document_error(const std::string& document, std::string_view expected)
{
    const auto path = write_profile(document, "invalid");
    check_profile_error([&] { (void)hbfsim::load_profile(path); }, expected);
    std::filesystem::remove(path);
}

// ---------------------------------------------------------------- arithmetic

void test_transfer_and_service()
{
    check(arch::transfer_ns(16384, 512'000'000'000ULL) == 32, "transfer exact");
    check(arch::transfer_ns(4096, 3'000'000'000ULL) == 1366, "transfer ceil");
    check(arch::transfer_ns(0, 1) == 0, "transfer zero bytes");
    check(arch::transfer_ns(1, 0) == 0, "transfer zero bandwidth");

    auto pool = linked_pool_params(1);
    auto read = arch::pool_service(pool, 16384, 0);
    check(read.valid, "linked read valid");
    check(read.latency_ns == 1000 && read.media_transfer_ns == 100 &&
              read.link_transfer_ns == 50 && read.link_rtt_ns == 400,
          "linked read parts");
    check(read.service_ns == 1000 + 100 + 400,
          "service = tR + the slower of media and link + rtt");
    const auto program = arch::pool_service(pool, 16384, 1);
    check(program.latency_ns == 5000 && program.service_ns == 5500,
          "program uses program latency");

    pool.flags = arch::kPoolPresent;  // no link
    read = arch::pool_service(pool, 16384, 0);
    check(read.valid && read.link_transfer_ns == 0 && read.link_rtt_ns == 0 &&
              read.service_ns == 1100,
          "local pool service is tR + media");
    pool.bandwidth_bytes_per_s = 1'000'000'000ULL;  // 16384 ns transfer
    check(arch::pool_service(pool, 16384, 0).service_ns == 1000 + 16384,
          "bandwidth-bound service still pays the sense");
    pool.stacks = 4;  // the same pool bandwidth split over 4 stacks
    check(arch::pool_service(pool, 16384, 0).media_transfer_ns == 4 * 16384,
          "one page uses one stack's share of the pool bandwidth");
    check(arch::stack_transfer_ns(4096, 4, 80'000'000'000ULL) == 205,
          "4 drives sharing 80 GB/s: 4 KiB at 20 GB/s, rounded up");

    pool = linked_pool_params(1);
    pool.bandwidth_bytes_per_s = 0;
    check(!arch::pool_service(pool, 16384, 0).valid, "zero media bandwidth invalid");
    pool = linked_pool_params(1);
    pool.link_bandwidth_bytes_per_s = 0;
    check(!arch::pool_service(pool, 16384, 0).valid, "zero link bandwidth invalid");
    pool = linked_pool_params(1);
    pool.read_latency_ns = 0;
    check(!arch::pool_service(pool, 16384, 0).valid, "zero latency invalid");
    check(!arch::pool_service(linked_pool_params(1), 16384, 2).valid,
          "unknown operation invalid");

    pool = linked_pool_params(1);
    check(arch::shared_native_bytes(pool, 16384) == 0, "not shared");
    pool.flags |= arch::kPoolSharedWithNative;
    check(arch::shared_native_bytes(pool, 16384) == 16384, "shared bytes counted");
}

void test_tail_reservation()
{
    auto step = arch::tail_step(100, 50, 10);
    check(step.start == 100 && step.end == 110, "tail busy: start at tail");
    step = arch::tail_step(100, 500, 10);
    check(step.start == 500 && step.end == 510, "tail idle: start at earliest");
    step = arch::tail_step(UINT64_MAX - 5, 0, 10);
    check(step.end == UINT64_MAX, "tail saturates");

    std::uint64_t tail = 0;
    SeqOps ops;
    const auto a = arch::reserve_tail(ops, &tail, 0, 100);
    const auto b = arch::reserve_tail(ops, &tail, 0, 100);
    const auto c = arch::reserve_tail(ops, &tail, 250, 100);
    check(a.start == 0 && a.end == 100, "first reservation");
    check(b.start == 100 && b.end == 200, "second queues behind first");
    check(c.start == 250 && c.end == 350, "idle gap is not back-filled");
    check(tail == 350, "tail advanced to last end");

    // Another thread moved the tail to 500 between the read and the
    // reservation: the reservation starts at the moved tail, with no
    // compare-and-swap retry loop.
    std::uint64_t contended = 0;
    InterferingOps interfering;
    interfering.watched = &contended;
    interfering.intervening_value = 500;
    const auto d = arch::reserve_tail(interfering, &contended, 0, 100);
    check(d.start == 500 && d.end == 600, "reservation starts at the moved tail");
    check(interfering.cas_calls == 0, "no compare-and-swap retry loop");
    check(contended == 600, "contended tail end");
}

// The device runs reserve_tail from thousands of warps on one stack tail; a
// compare-and-swap retry loop there costs milliseconds per launch (all warps
// spin on one word). The reservation must be loop-free (no CAS at all) and,
// run sequentially, give exactly tail_step's FIFO schedule.
void test_tail_reservation_loop_free()
{
    std::mt19937_64 random(20261218);
    std::uint64_t tail = 0;
    std::uint64_t reference = 0;
    CountingOps ops;
    bool equal = true;
    for (int i = 0; i < 20000; ++i) {
        const auto earliest = random() % (reference + 2000);
        const auto duration = random() % 300;
        const auto want = arch::tail_step(reference, earliest, duration);
        const auto got = arch::reserve_tail(ops, &tail, earliest, duration);
        equal = equal && got.start == want.start && got.end == want.end &&
                tail == want.end;
        reference = want.end;
    }
    check(equal, "sequential reserve_tail equals tail_step");
    check(ops.cas_calls == 0, "reserve_tail issues no compare-and-swap");
}

// Concurrent reservations with different earliest starts: every interval has
// the requested length, starts at or after its own earliest start, and no
// two intervals overlap.
void test_tail_reservation_threads_earliest()
{
    constexpr int kThreads = 8;
    constexpr int kPerThread = 2000;
    alignas(8) std::uint64_t tail = 0;
    std::vector<std::vector<std::pair<arch::TailStep, std::uint64_t>>> steps(kThreads);
    std::vector<std::thread> threads;
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&, t] {
            AtomicOps ops;
            std::mt19937_64 random(1000 + t);
            for (int i = 0; i < kPerThread; ++i) {
                const auto earliest =
                    static_cast<std::uint64_t>(i) * 50 + random() % 400;
                const auto duration = 1 + random() % 20;
                const auto step = arch::reserve_tail(ops, &tail, earliest, duration);
                steps[t].push_back({step, earliest});
            }
        });
    }
    for (auto& thread : threads) {
        thread.join();
    }
    std::vector<std::pair<arch::TailStep, std::uint64_t>> all;
    for (const auto& s : steps) {
        all.insert(all.end(), s.begin(), s.end());
    }
    std::sort(all.begin(), all.end(), [](const auto& l, const auto& r) {
        return l.first.start < r.first.start;
    });
    bool ok = true;
    for (std::size_t i = 0; i < all.size(); ++i) {
        ok = ok && all[i].first.start >= all[i].second &&
             all[i].first.end > all[i].first.start &&
             (i == 0 || all[i].first.start >= all[i - 1].first.end);
    }
    check(ok, "concurrent reservations start at or after their earliest start and do not overlap");
    check(tail >= all.back().first.end, "tail covers the last reservation");
}

void test_tail_reservation_threads()
{
    constexpr int kThreads = 8;
    constexpr int kPerThread = 2000;
    constexpr std::uint64_t kDuration = 7;
    alignas(8) std::uint64_t tail = 0;
    std::vector<std::vector<arch::TailStep>> steps(kThreads);
    std::vector<std::thread> threads;
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&, t] {
            AtomicOps ops;
            for (int i = 0; i < kPerThread; ++i) {
                steps[t].push_back(arch::reserve_tail(ops, &tail, 0, kDuration));
            }
        });
    }
    for (auto& thread : threads) {
        thread.join();
    }
    std::vector<arch::TailStep> all;
    for (const auto& s : steps) {
        all.insert(all.end(), s.begin(), s.end());
    }
    std::sort(all.begin(), all.end(),
              [](const auto& l, const auto& r) { return l.start < r.start; });
    bool contiguous = all.front().start == 0;
    for (std::size_t i = 0; i < all.size(); ++i) {
        contiguous = contiguous && all[i].end == all[i].start + kDuration &&
                     (i == 0 || all[i].start == all[i - 1].end);
    }
    check(contiguous, "concurrent reservations are disjoint and back to back");
    check(tail == kThreads * kPerThread * kDuration, "concurrent tail total");
}

void test_pool_schedule()
{
    arch::ArchPoolTable table{};
    table.pools[0] = linked_pool_params(2);
    SeqOps ops;
    // Pages 0 and 2 share stack 0, page 1 is on stack 1; one shared link.
    const auto p0 = arch::reserve_pool(ops, table, 0, 0, 16384, 0, 0, 1);
    const auto p1 = arch::reserve_pool(ops, table, 0, 1, 16384, 0, 0, 1);
    const auto p2 = arch::reserve_pool(ops, table, 0, 2, 16384, 0, 0, 1);
    check(p0.valid && p1.valid && p2.valid, "schedules valid");
    check(p0.stack == 0 && p1.stack == 1 && p2.stack == 0, "page interleave");
    check(p0.media_start == 1000 && p0.media_end == 1100 && p0.media_ready == 1100,
          "p0 media: the sense, then the transfer");
    check(p0.link_start == 1000 && p0.link_end == 1100 && p0.ready_ns == 1500,
          "p0 link forwards the page while the stack sends it, then rtt");
    check(p1.media_start == 1000 && p1.link_start == 1050 && p1.ready_ns == 1500,
          "p1 parallel media, serialized link");
    check(p2.media_start == 1100 && p2.media_end == 1200,
          "p2 queues behind p0 on stack 0, its sense overlaps p0's transfer");
    check(p2.link_start == 1100 && p2.ready_ns == 1600, "p2 link keeps up with the stack");
    check(table.tails[0].stack_tail_ns[0] == 200 &&
              table.tails[0].stack_tail_ns[1] == 100 &&
              table.tails[0].link_tail_ns == 150,
          "tails count the request side of the pipeline");

    // time_scale multiplies every duration.
    arch::ArchPoolTable scaled{};
    scaled.pools[0] = linked_pool_params(1);
    const auto s0 = arch::reserve_pool(ops, scaled, 0, 0, 16384, 0, 10, 3);
    check(s0.media_start == 10 + 3000 && s0.media_end == 3010 + 300 &&
              s0.link_end == 3310 && s0.ready_ns == 3310 + 1200,
          "time_scale applied to tR, transfers and rtt");

    // Without a link the ready time is the media ready time.
    arch::ArchPoolTable local{};
    local.pools[0] = linked_pool_params(1);
    local.pools[0].flags = arch::kPoolPresent;
    const auto l0 = arch::reserve_pool(ops, local, 0, 0, 16384, 0, 0, 1);
    const auto l1 = arch::reserve_pool(ops, local, 0, 0, 16384, 0, 0, 1);
    check(l0.ready_ns == 1100 && l1.ready_ns == 1200 && l1.media_start == 1100,
          "local pool: one sense for the batch, transfers in line");
    check(local.tails[0].link_tail_ns == 0, "local pool never touches link tail");

    check(!arch::reserve_pool(ops, local, 1, 0, 16384, 0, 0, 1).valid,
          "absent pool rejected");
    check(!arch::reserve_pool(ops, local, arch::kMaxPools, 0, 16384, 0, 0, 1).valid,
          "out-of-range pool rejected");
    check(!arch::reserve_pool(ops, local, 0, 0, 16384, 0, 0, 0).valid,
          "zero time_scale rejected");
}

// The placements differ in where the pages come from, not in how a batch is
// pipelined: a pool read directly and the same pool behind an equally fast
// link (the daisy chain at 0 % hits) finish a batch at the same time, a
// slower link takes over the stream, and batch_ns is the page-by-page result.
void test_batches_agree_across_pools()
{
    constexpr std::uint64_t kPages = 6144, kStart = 5000;
    arch::PoolParams direct{};
    direct.read_latency_ns = 20'000;
    direct.program_latency_ns = 100'000;
    direct.bandwidth_bytes_per_s = 1'365'333'333'334ULL;  // 3 ns per 4 KiB page
    direct.stacks = 1;
    direct.page_bytes = 4096;
    direct.flags = arch::kPoolPresent;
    auto chain = direct;
    chain.flags |= arch::kPoolHasLink | arch::kPoolSharedWithNative;
    chain.link_bandwidth_bytes_per_s = direct.bandwidth_bytes_per_s;
    auto remote = direct;
    remote.flags |= arch::kPoolHasLink;
    remote.link_bandwidth_bytes_per_s = 48'000'000'000ULL;  // 86 ns per page
    remote.link_rtt_ns = 300;
    const auto last = [&](const arch::PoolParams& p) {
        arch::ArchPoolTable table{};
        table.pools[0] = p;
        SeqOps ops;
        std::uint64_t end = 0;
        for (std::uint64_t page = 0; page < kPages; ++page) {
            end = std::max(end, arch::reserve_pool(ops, table, 0, page, 4096, 0, kStart, 1).ready_ns);
        }
        return end - kStart;
    };
    check(last(direct) == 20'000 + 3 * kPages, "direct pool: one sense, then the stream");
    check(last(chain) == last(direct), "an equally fast link in series adds nothing");
    check(last(remote) == 20'000 + 86 * kPages + 300, "a slower link sets the stream");
    check(last(direct) == arch::batch_ns(20'000, 3 * kPages, 0, 0) &&
              last(remote) == arch::batch_ns(20'000, 3 * kPages, 86 * kPages, 300),
          "batch_ns is the page-by-page schedule");
    // The same pages over 8 stacks of an eighth of the bandwidth each.
    auto striped = direct;
    striped.stacks = 8;
    check(last(striped) == 20'000 + 24 * (kPages / 8), "even stripes keep the pool's bandwidth");
}

void test_pool_selection()
{
    arch::ArchPoolTable table{};
    table.default_pool = 2;
    table.pools[2] = linked_pool_params(1);
    table.pools[5] = linked_pool_params(1);
    check(arch::encode_range_pool(0) == 1 && arch::encode_range_pool(5) == 6,
          "selector is id + 1");
    auto s = arch::select_pool(table, 0);
    check(s.valid && s.index == 2, "reserved1 == 0 selects default pool");
    s = arch::select_pool(table, arch::encode_range_pool(5));
    check(s.valid && s.index == 5, "explicit pool");
    check(!arch::select_pool(table, arch::encode_range_pool(4)).valid,
          "explicit absent pool rejected");
    check(!arch::select_pool(table, 0x100).valid, "nonzero high bits rejected");
    check(!arch::select_pool(table, 0xff).valid, "id 254 out of range");
    table.default_pool = 7;
    check(!arch::select_pool(table, 0).valid, "absent default pool rejected");
}

void test_table_classification()
{
    arch::ArchPoolTable table{};
    table.magic = arch::kTableMagic;
    table.version = arch::kTableVersion;
    table.table_bytes = sizeof(arch::ArchPoolTable);
    table.generation = 9;
    check(arch::classify_table(0, 0, nullptr, 9) == arch::TableState::Absent,
          "zero slots mean legacy single-channel path");
    check(arch::classify_table(0x1000, 0, nullptr, 9) == arch::TableState::Invalid,
          "address without size invalid");
    check(arch::classify_table(0, sizeof(table), nullptr, 9) ==
              arch::TableState::Invalid,
          "size without address invalid");
    check(arch::classify_table(0x1000, sizeof(table), &table, 9) ==
              arch::TableState::Valid,
          "valid table");
    check(arch::classify_table(0x1000, sizeof(table), &table, 10) ==
              arch::TableState::Invalid,
          "stale generation invalid");
    check(arch::classify_table(0x1000, sizeof(table) - 64, &table, 9) ==
              arch::TableState::Invalid,
          "size mismatch invalid");
    table.magic = 0;
    check(arch::classify_table(0x1000, sizeof(table), &table, 9) ==
              arch::TableState::Invalid,
          "bad magic invalid");
}

// ---------------------------------------------------------------- tag arrays

struct TagHarness {
    std::vector<arch::TagSet> sets;
    std::vector<arch::TagEntry> entries;
    arch::TagArrayDesc desc{};
    TagHarness(std::uint32_t set_count, std::uint32_t ways,
               arch::ReplacementPolicy policy, std::uint64_t seed = 0)
        : sets(set_count), entries(std::size_t{set_count} * ways)
    {
        desc.sets_address = reinterpret_cast<std::uintptr_t>(sets.data());
        desc.entries_address = reinterpret_cast<std::uintptr_t>(entries.data());
        desc.sets = set_count;
        desc.ways = ways;
        desc.policy = static_cast<std::uint32_t>(policy);
        desc.page_bytes = 16384;
        desc.seed = seed;
    }
};

struct CountingFill {
    std::uint64_t ready;
    int* calls;
    arch::FillResult operator()() const
    {
        ++*calls;
        return {ready, true};
    }
};

void test_tag_clock()
{
    TagHarness h(1, 2, arch::ReplacementPolicy::Clock);
    SeqOps ops;
    int calls = 0;
    const std::uint64_t A = 11, B = 22, C = 33;
    auto r = arch::tag_access(ops, h.desc, A, 0, 0, CountingFill{10, &calls});
    check(r.outcome == arch::TagOutcome::Miss && r.ready_ns == 10 && calls == 1,
          "A miss fills");
    r = arch::tag_access(ops, h.desc, B, 0, 0, CountingFill{20, &calls});
    check(r.outcome == arch::TagOutcome::Miss && !r.evicted && calls == 2, "B miss");
    r = arch::tag_access(ops, h.desc, A, 0, 100, CountingFill{99, &calls});
    check(r.outcome == arch::TagOutcome::Hit && r.ready_ns == 10 && calls == 2,
          "A hit keeps first ready time, no fill");
    r = arch::tag_access(ops, h.desc, C, 0, 100, CountingFill{130, &calls});
    check(r.outcome == arch::TagOutcome::Miss && r.evicted && r.evicted_tag == A,
          "CLOCK: second chance evicts A after clearing both reference bits");
    r = arch::tag_access(ops, h.desc, B, 0, 200, CountingFill{999, &calls});
    check(r.outcome == arch::TagOutcome::Hit, "B survived");
    r = arch::tag_access(ops, h.desc, A, 0, 200, CountingFill{230, &calls});
    check(r.outcome == arch::TagOutcome::Miss, "A was evicted");
    check(h.sets[0].lock == 0, "lock released");
}

void test_tag_inflight()
{
    TagHarness h(1, 2, arch::ReplacementPolicy::Clock);
    SeqOps ops;
    int calls = 0;
    auto r = arch::tag_access(ops, h.desc, 1, 0, 0, CountingFill{1000, &calls});
    r = arch::tag_access(ops, h.desc, 1, 0, 500, CountingFill{7, &calls});
    check(r.outcome == arch::TagOutcome::Hit && r.ready_ns == 1000 && calls == 1,
          "demand access to an in-flight fill returns the fill's ready time");
    check(arch::wait_ns(r.ready_ns, 500) == 500, "and must wait 500 ns");
    check(arch::wait_ns(r.ready_ns, 1500) == 0, "no wait once filled");

    // In-flight entries are not CLOCK victims while a filled one exists.
    TagHarness g(1, 2, arch::ReplacementPolicy::Clock);
    (void)arch::tag_access(ops, g.desc, 1, 0, 0, CountingFill{1000, &calls});
    (void)arch::tag_access(ops, g.desc, 2, 0, 0, CountingFill{5, &calls});
    r = arch::tag_access(ops, g.desc, 3, 0, 10, CountingFill{40, &calls});
    check(r.outcome == arch::TagOutcome::Miss && r.evicted && r.evicted_tag == 2,
          "in-flight entry 1 kept, filled entry 2 evicted");
}

void test_tag_random_deterministic()
{
    auto run = [](std::uint64_t seed) {
        TagHarness h(2, 4, arch::ReplacementPolicy::Random, seed);
        SeqOps ops;
        int calls = 0;
        std::vector<std::uint64_t> evicted;
        for (std::uint64_t key = 1; key <= 200; ++key) {
            const auto r = arch::tag_access(ops, h.desc, (key * 7) % 61 + 1, 0,
                                            key * 10, CountingFill{key * 10, &calls});
            evicted.push_back(r.evicted ? r.evicted_tag : 0);
        }
        return evicted;
    };
    const auto a = run(42);
    const auto b = run(42);
    check(a == b, "random replacement is deterministic for a seed");
    check(std::count_if(a.begin(), a.end(), [](auto v) { return v != 0; }) > 0,
          "random policy evicts");
}

void test_tag_epochs()
{
    TagHarness h(4, 4, arch::ReplacementPolicy::Clock);
    SeqOps ops;
    int calls = 0;
    auto r = arch::tag_access(ops, h.desc, 5, 1, 0, CountingFill{100, &calls});
    check(r.outcome == arch::TagOutcome::Miss, "first touch in launch 1");
    r = arch::tag_access(ops, h.desc, 5, 1, 10, CountingFill{100, &calls});
    check(r.outcome == arch::TagOutcome::Hit && r.ready_ns == 100,
          "repeat in launch 1 filtered, keeps ready time");
    r = arch::tag_access(ops, h.desc, 5, 2, 20, CountingFill{300, &calls});
    check(r.outcome == arch::TagOutcome::Miss && !r.evicted,
          "launch 2 charges again; stale entry reuse is not an eviction");
    check(calls == 2, "two fills");
}

void test_tag_threads()
{
    // Many threads hammer a small array; every access is either a hit or a
    // miss that called fill exactly once, and the lock words end released.
    TagHarness h(8, 4, arch::ReplacementPolicy::Clock);
    std::atomic<int> fills{0};
    std::atomic<int> misses{0};
    struct AtomicFill {
        std::atomic<int>* fills;
        arch::FillResult operator()() const
        {
            fills->fetch_add(1);
            return {1, true};
        }
    };
    std::vector<std::thread> threads;
    for (int t = 0; t < 8; ++t) {
        threads.emplace_back([&, t] {
            AtomicOps ops;
            for (int i = 0; i < 5000; ++i) {
                const std::uint64_t key = (i * 13 + t) % 97 + 1;
                const auto r = arch::tag_access(ops, h.desc, key, 0, 2,
                                                AtomicFill{&fills});
                if (r.outcome == arch::TagOutcome::Miss) {
                    misses.fetch_add(1);
                }
            }
        });
    }
    for (auto& thread : threads) {
        thread.join();
    }
    check(fills.load() == misses.load(), "one fill per miss under contention");
    bool released = true;
    for (const auto& set : h.sets) {
        released = released && set.lock == 0;
    }
    check(released, "all set locks released");
}

// ---------------------------------------------------------------- full access

hbfsim::Profile pooled_profile(bool cache, bool filter, bool shared = false)
{
    auto profile = base_profile();
    auto pool = hbf_pool(0);
    if (shared) {
        pool.link = hbfsim::PoolLinkProfile{.rtt_ns = 400,
                                            .bandwidth_bytes_per_s = 327'680'000'000ULL,
                                            .shared_with_native = true};
    }
    profile.pools.push_back(pool);
    if (cache) {
        profile.arch_hbm_cache = hbfsim::HbmCacheProfile{
            .bytes = 16384ULL * 4 * 4,
            .page_bytes = 16384,
            .ways = 4,
            .policy = arch::ReplacementPolicy::Clock,
            .seed = 0,
        };
    }
    if (filter) {
        profile.charge_filter = hbfsim::ChargeFilter::PerLaunchPage;
        profile.charge_filter_slots = 64;
    }
    hbfsim::validate_profile(profile);
    return profile;
}

void test_access_uncached()
{
    auto image = host_image(pooled_profile(false, false));
    auto& table = *image.table;
    SeqOps ops;
    auto a = arch::arch_access(ops, table, 0, 4, 16384, 0, 0, 1, 1);
    auto b = arch::arch_access(ops, table, 0, 4, 16384, 0, 0, 1, 1);
    check(a.valid && a.charged && a.ready_ns == 1100, "uncached first access");
    check(b.valid && b.charged && b.ready_ns == 1200 && b.service_ns == 1100,
          "uncached repeat is charged again (no filter)");
    check(a.cache == arch::CacheOutcome::None && a.filter == arch::FilterOutcome::None,
          "no cache, no filter");
    check(table.counters[0].requests == 2 && table.counters[0].demand_requests == 2 &&
              table.counters[0].bytes == 2 * 16384 &&
              table.counters[0].service_ns == 2200,
          "uncached counters");
}

void test_access_cached()
{
    auto image = host_image(pooled_profile(true, false, true));
    auto& table = *image.table;
    check((table.flags & arch::kTableCacheEnabled) != 0, "cache enabled flag");
    SeqOps ops;
    // Miss: tR 1000, media 100 with the link (50) inside it, rtt 400 -> 1500.
    auto miss = arch::arch_access(ops, table, 0, 9, 16384, 0, 0, 0, 1);
    check(miss.valid && miss.charged && miss.cache == arch::CacheOutcome::Miss &&
              miss.ready_ns == 1500,
          "cache miss charges the pool");
    auto inflight = arch::arch_access(ops, table, 0, 9, 16384, 0, 700, 0, 1);
    check(inflight.valid && !inflight.charged &&
              inflight.cache == arch::CacheOutcome::InflightHit &&
              inflight.ready_ns == 1500,
          "demand access during the fill waits for ready_ns");
    auto hit = arch::arch_access(ops, table, 0, 9, 16384, 0, 2000, 0, 1);
    check(hit.valid && !hit.charged && hit.cache == arch::CacheOutcome::Hit &&
              arch::wait_ns(hit.ready_ns, 2000) == 0,
          "filled page is a native hit");
    const auto& c = table.counters[0];
    check(c.cache_misses == 1 && c.cache_inflight_hits == 1 && c.cache_hits == 1,
          "cache counters");
    check(c.shared_native_bytes == 16384 && c.link_bytes == 16384,
          "fill bytes counted on the link shared with native traffic");

    // Writes are write-through, no-allocate: charged with program latency and
    // never inserted.
    auto write = arch::arch_access(ops, table, 0, 40, 16384, 1, 3000, 0, 1);
    check(write.valid && write.charged && write.cache == arch::CacheOutcome::Bypass,
          "write bypasses the cache");
    auto after_write = arch::arch_access(ops, table, 0, 40, 16384, 0, 9000, 0, 1);
    check(after_write.cache == arch::CacheOutcome::Miss, "write did not allocate");
}

void test_access_cache_eviction_counts()
{
    auto image = host_image(pooled_profile(true, false));
    auto& table = *image.table;
    SeqOps ops;
    // 16 frames total; touching 64 distinct pages must evict.
    std::uint64_t now = 0;
    for (std::uint64_t page = 0; page < 64; ++page) {
        (void)arch::arch_access(ops, table, 0, page, 16384, 0, now, 0, 1);
        now += 100000;
    }
    check(table.counters[0].cache_misses == 64, "64 cold misses");
    check(table.counters[0].cache_evictions == 64 - 16, "48 evictions");
}

void test_access_uncached_pool_with_cache()
{
    auto profile = pooled_profile(true, false);
    profile.pools[0].hbm_cached = false;
    auto second = hbf_pool(1);
    profile.pools.push_back(second);
    hbfsim::validate_profile(profile);
    auto image = host_image(profile);
    SeqOps ops;
    auto a = arch::arch_access(ops, *image.table, 0, 1, 16384, 0, 0, 0, 1);
    auto b = arch::arch_access(ops, *image.table, 0, 1, 16384, 0, 5000, 0, 1);
    check(a.cache == arch::CacheOutcome::Bypass && b.charged,
          "pool with hbm_cached=false bypasses the HBM cache");
    auto c = arch::arch_access(ops, *image.table, 1, 1, 16384, 0, 0, 0, 1);
    check(c.cache == arch::CacheOutcome::Miss, "cached pool uses it");
}

void test_access_filter()
{
    auto image = host_image(pooled_profile(false, true));
    auto& table = *image.table;
    check((table.flags & arch::kTableFilterEnabled) != 0, "filter flag");
    SeqOps ops;
    auto first = arch::arch_access(ops, table, 0, 3, 16384, 0, 0, 77, 1);
    auto repeat = arch::arch_access(ops, table, 0, 3, 16384, 0, 10, 77, 1);
    auto next_launch = arch::arch_access(ops, table, 0, 3, 16384, 0, 5000, 78, 1);
    check(first.charged && first.filter == arch::FilterOutcome::First,
          "first touch in a launch is charged");
    check(!repeat.charged && repeat.filter == arch::FilterOutcome::Repeat &&
              repeat.ready_ns == first.ready_ns,
          "repeat in the same launch is free but waits for the first touch");
    check(next_launch.charged && next_launch.filter == arch::FilterOutcome::First,
          "a new launch charges again");
    check(table.counters[0].filter_repeats == 1 && table.counters[0].requests == 2,
          "filter counters");
}

void test_access_filter_and_cache()
{
    auto image = host_image(pooled_profile(true, true));
    SeqOps ops;
    auto a = arch::arch_access(ops, *image.table, 0, 3, 16384, 0, 0, 1, 1);
    auto b = arch::arch_access(ops, *image.table, 0, 3, 16384, 0, 5000, 2, 1);
    check(a.charged && a.cache == arch::CacheOutcome::Miss, "launch 1 misses HBM");
    check(!b.charged && b.filter == arch::FilterOutcome::First &&
              b.cache == arch::CacheOutcome::Hit,
          "launch 2: first touch passes the filter and hits HBM");
}

void test_prefetch()
{
    auto image = host_image(pooled_profile(true, false));
    auto& table = *image.table;
    SeqOps ops;
    check(!arch::prefetch_hit(ops, table, 0, 12) &&
              table.counters[0].prefetch_requests == 0,
          "probe misses without reserving or filling a page");
    auto p = arch::arch_prefetch_page(ops, table, 0, 12, 16384, 0, 1);
    check(p.valid && p.issued && p.ready_ns == 1100,
          "prefetch reserves the pool and records ready_ns in the tag");
    check(arch::prefetch_hit(ops, table, 0, 12),
          "in-flight prefetch hit does not replace the ready time");
    auto demand = arch::arch_access(ops, table, 0, 12, 16384, 0, 300, 0, 1);
    check(demand.cache == arch::CacheOutcome::InflightHit && !demand.charged &&
              arch::wait_ns(demand.ready_ns, 300) == 800,
          "demand during a prefetch waits only for the remainder");
    auto again = arch::arch_prefetch_page(ops, table, 0, 12, 16384, 400, 1);
    check(again.valid && !again.issued, "prefetch of a present page is a no-op");
    check(table.counters[0].prefetch_requests == 1 &&
              table.counters[0].prefetch_already_present == 2 &&
              table.counters[0].demand_requests == 0,
          "prefetch counters");

    auto uncached = host_image(pooled_profile(false, false));
    check(!arch::arch_prefetch_page(ops, *uncached.table, 0, 1, 16384, 0, 1).valid,
          "prefetch without an HBM cache is rejected");
}

// ---------------------------------------------------------------- layout / ABI

void test_layout_and_abi()
{
    const auto layout = arch::arch_pool_layout(8, 4, 16, 4);
    check(layout.cache_sets_offset % 64 == 0 && layout.cache_entries_offset % 64 == 0 &&
              layout.filter_sets_offset % 64 == 0 &&
              layout.filter_entries_offset % 64 == 0 && layout.total_bytes % 64 == 0,
          "64-byte aligned sections");
    check(layout.cache_sets_offset >= sizeof(arch::ArchPoolTable), "table first");
    check(layout.cache_entries_offset >= layout.cache_sets_offset + 8 * sizeof(arch::TagSet),
          "cache entries after sets");
    check(layout.filter_sets_offset >=
              layout.cache_entries_offset + 32 * sizeof(arch::TagEntry),
          "filter after cache");
    check(layout.total_bytes >= layout.filter_entries_offset + 64 * sizeof(arch::TagEntry),
          "total covers filter entries");
    const auto none = arch::arch_pool_layout(0, 0, 0, 0);
    check(none.total_bytes == (sizeof(arch::ArchPoolTable) + 63) / 64 * 64,
          "no tag arrays: table only");

    static_assert(offsetof(hbfsim::device::SharedRangeRecord, reserved1) == 56);
    static_assert(offsetof(hbfsim::host_service::SharedRangeRecord, reserved1) == 56);
    static_assert(offsetof(hbfsim::device::SharedControlHeader, reserved_device_state) ==
                  offsetof(hbfsim::host_service::SharedControlHeader,
                           reserved_device_state));
    static_assert(arch::kHeaderTableAddressSlot == 0 && arch::kHeaderTableBytesSlot == 1);
}

// ---------------------------------------------------------------- profile

void test_profile_parsing()
{
    // Every pre-existing profile (everything outside configs/profiles/arch/
    // and the UCIe topology fragments) still loads and keeps the legacy
    // single-channel path.
    int legacy_count = 0;
    for (const auto& entry :
         std::filesystem::recursive_directory_iterator("configs/profiles")) {
        const auto name = entry.path().string();
        if (!entry.is_regular_file() || entry.path().extension() != ".json" ||
            name.find("/ucie/") != std::string::npos ||
            name.find("/arch/") != std::string::npos) {
            continue;
        }
        try {
            const auto legacy = hbfsim::load_profile(entry.path());
            check(legacy.pools.empty() && !legacy.arch_hbm_cache &&
                      legacy.charge_filter == hbfsim::ChargeFilter::None &&
                      !legacy.default_pool,
                  "legacy profile has no pools: " + name);
            ++legacy_count;
        } catch (const hbfsim::ProfileError& error) {
            check(false, "legacy profile still loads: " + name + ": " + error.what());
        }
    }
    check(legacy_count >= 4, "legacy profiles were found");

    const auto path = write_profile(
        pooled_document(kOnePool, R"JSON(,
  "default_pool": 3,
  "hbm_cache": {"bytes": 1073741824, "page_bytes": 16384, "ways": 16,
                "policy": "random", "seed": 99},
  "charge_filter": "per_launch_page")JSON"),
        "valid");
    const auto profile = hbfsim::load_profile(path);
    std::filesystem::remove(path);
    check(profile.pools.size() == 1, "one pool parsed");
    const auto& pool = profile.pools.front();
    check(pool.id == 3 && pool.kind == arch::PoolKind::LinkRemote &&
              pool.read_latency_ns == 20000 &&
              pool.program_latency_ns == 100000 &&  // defaults to profile value
              pool.bandwidth_bytes_per_s == 384'000'000'000ULL &&
              pool.stacks == 4 && pool.page_bytes == 16384 &&
              pool.capacity_bytes == 1099511627776ULL && pool.hbm_cached,
          "pool fields and defaults");
    check(pool.link && pool.link->rtt_ns == 1500 &&
              pool.link->bandwidth_bytes_per_s == 64'000'000'000ULL &&
              pool.link->shared_with_native,
          "link fields");
    check(profile.default_pool && *profile.default_pool == 3, "default pool");
    check(profile.arch_hbm_cache && profile.arch_hbm_cache->bytes == 1073741824ULL &&
              profile.arch_hbm_cache->ways == 16 &&
              profile.arch_hbm_cache->policy == arch::ReplacementPolicy::Random &&
              profile.arch_hbm_cache->seed == 99,
          "hbm_cache fields");
    check(profile.charge_filter == hbfsim::ChargeFilter::PerLaunchPage &&
              profile.charge_filter_slots == arch::kDefaultFilterSlots,
          "charge filter");

    const auto image = hbfsim::make_arch_pool_image(profile, 41, 0x10000);
    const auto& t = image.table;
    check(t.magic == arch::kTableMagic && t.version == arch::kTableVersion &&
              t.table_bytes == sizeof(arch::ArchPoolTable) && t.generation == 41,
          "image header");
    check(t.default_pool == 3 && t.pool_count == 1, "image default pool");
    check((t.pools[3].flags & arch::kPoolPresent) &&
              (t.pools[3].flags & arch::kPoolHasLink) &&
              (t.pools[3].flags & arch::kPoolSharedWithNative) &&
              (t.pools[3].flags & arch::kPoolHbmCached) &&
              !(t.pools[0].flags & arch::kPoolPresent),
          "image pool flags");
    check(t.pools[3].bandwidth_bytes_per_s == 384'000'000'000ULL &&
              t.pools[3].stacks == 4 && t.pools[3].link_rtt_ns == 1500 &&
              t.pools[3].link_bandwidth_bytes_per_s == 64'000'000'000ULL &&
              t.pools[3].id == 3,
          "image pool params");
    check(t.cache.ways == 16 && t.cache.sets == 1073741824ULL / 16384 / 16 &&
              t.cache.policy == static_cast<std::uint32_t>(arch::ReplacementPolicy::Random) &&
              t.cache.seed == 99,
          "image cache geometry");
    check(t.filter.ways == arch::kFilterWays &&
              t.filter.sets == arch::kDefaultFilterSlots / arch::kFilterWays,
          "image filter geometry");
    const auto layout = arch::arch_pool_layout(t.cache.sets, t.cache.ways,
                                               t.filter.sets, t.filter.ways);
    check(t.cache.sets_address == 0x10000 + layout.cache_sets_offset &&
              t.filter.entries_address == 0x10000 + layout.filter_entries_offset &&
              image.allocation_bytes == layout.total_bytes,
          "image addresses");
    check((t.flags & arch::kTableCacheEnabled) && (t.flags & arch::kTableFilterEnabled),
          "image table flags");
}

void test_interleaved_tsv()
{
    const auto path = write_profile(pooled_document(R"JSON([{"id":0, "kind":"hbf",
        "read_latency_ns":20000, "bandwidth_bytes_per_s":1536000000000,
        "stacks":8, "native_tsv_utilization":0.5}])JSON"), "tsv");
    auto profile = hbfsim::load_profile(path);
    std::filesystem::remove(path);
    profile.page_bytes = profile.pools[0].page_bytes = 4096;
    auto table = hbfsim::make_arch_pool_image(profile, 1, 0).table;
    SeqOps ops;
    const auto page = [&](auto index) { return arch::reserve_pool(ops, table, 0, index, 4096, 0, 0, 1); };
    check(page(7).media_end == 20043, "native reserve leaves 96 GB/s per stack");
    check(page(8).media_end == 20043 && page(15).media_end == 20086, "only equal stripes serialize");
}

void test_profile_rejections()
{
    check_document_error(pooled_document(kOnePool, R"JSON(, "default_pool": 1)JSON"),
                         "default_pool refers to an unknown pool id");
    check_document_error(
        pooled_document(R"JSON([{"id": 0, "kind": "hbf", "read_latency_ns": 1,
          "bandwidth_bytes_per_s": 0, "stacks": 1}])JSON"),
        "pool bandwidth_bytes_per_s must be greater than zero");
    check_document_error(
        pooled_document(R"JSON([{"id": 0, "kind": "hbf", "read_latency_ns": 1,
          "bandwidth_bytes_per_s": 1, "stacks": 1,
          "link": {"rtt_ns": 1, "bandwidth_bytes_per_s": 0}}])JSON"),
        "pool link bandwidth_bytes_per_s must be greater than zero");
    check_document_error(
        pooled_document(R"JSON([{"id": 8, "kind": "hbf", "read_latency_ns": 1,
          "bandwidth_bytes_per_s": 1, "stacks": 1}])JSON"),
        "pool id must be an integer in [0, 8)");
    check_document_error(
        pooled_document(R"JSON([{"id": -1, "kind": "hbf", "read_latency_ns": 1,
          "bandwidth_bytes_per_s": 1, "stacks": 1}])JSON"),
        "pool id must be an integer in [0, 8)");
    check_document_error(
        pooled_document(R"JSON([
          {"id": 1, "kind": "hbf", "read_latency_ns": 1, "bandwidth_bytes_per_s": 1, "stacks": 1},
          {"id": 1, "kind": "nvme", "read_latency_ns": 1, "bandwidth_bytes_per_s": 1, "stacks": 1}])JSON"),
        "duplicate pool id");
    check_document_error(
        pooled_document(R"JSON([{"id": 0, "kind": "unknown", "read_latency_ns": 1,
          "bandwidth_bytes_per_s": 1, "stacks": 1}])JSON"),
        "pool kind must be one of hbf, nvme, link_remote");
    check_document_error(
        pooled_document(R"JSON([{"id": 0, "kind": "link_remote", "read_latency_ns": 1,
          "bandwidth_bytes_per_s": 1, "stacks": 1}])JSON"),
        "link_remote pool requires a link");
    check_document_error(
        pooled_document(R"JSON([{"id": 0, "kind": "hbf", "read_latency_ns": 1,
          "bandwidth_bytes_per_s": 1, "stacks": 1, "bandwith": 3}])JSON"),
        "unknown key in pool: bandwith");
    check_document_error(pooled_document("[]"),
                         "pools must be a non-empty array of at most 8 pools");
    check_document_error(
        pooled_document(kOnePool, R"JSON(, "hbm_cache": {"bytes": 2199023255552,
          "page_bytes": 16384, "ways": 16, "policy": "clock"})JSON"),
        "hbm_cache bytes must not exceed the capacity of the pools it caches");
    check_document_error(
        pooled_document(kOnePool, R"JSON(, "hbm_cache": {"bytes": 1048576,
          "page_bytes": 4096, "ways": 16, "policy": "clock"})JSON"),
        "hbm_cache page_bytes must equal the profile page_bytes");
    check_document_error(
        pooled_document(kOnePool, R"JSON(, "hbm_cache": {"bytes": 1048576,
          "page_bytes": 16384, "ways": 33, "policy": "clock"})JSON"),
        "hbm_cache ways must be in [1, 32]");
    check_document_error(
        pooled_document(kOnePool, R"JSON(, "hbm_cache": {"bytes": 245760,
          "page_bytes": 16384, "ways": 16, "policy": "clock"})JSON"),
        "hbm_cache bytes must hold at least one set of page_bytes * ways");
    {
        // 65 pages with 16 ways: rounded down to 4 whole sets (64 pages).
        const auto path = write_profile(
            pooled_document(kOnePool, R"JSON(, "hbm_cache": {"bytes": 1064960,
              "page_bytes": 16384, "ways": 16})JSON"),
            "rounded");
        const auto rounded = hbfsim::load_profile(path);
        std::filesystem::remove(path);
        const auto image = hbfsim::make_arch_pool_image(rounded, 1, 0);
        check(image.table.cache.sets == 4 && image.table.cache.ways == 16 &&
                  image.table.cache.policy ==
                      static_cast<std::uint32_t>(arch::ReplacementPolicy::Clock),
              "cache sets rounded down; policy defaults to clock");
    }
    check_document_error(
        pooled_document(kOnePool, R"JSON(, "hbm_cache": {"bytes": 1048576,
          "page_bytes": 16384, "ways": 16, "policy": "lru"})JSON"),
        "hbm_cache policy must be clock or random");
    check_document_error(pooled_document(kOnePool, R"JSON(, "charge_filter": "l2")JSON"),
                         "charge_filter must be none or per_launch_page");

    // Struct-level checks (the loader calls validate_profile too).
    auto profile = pooled_profile(false, false);
    profile.pools[0].stacks = 0;
    check_profile_error([&] { hbfsim::validate_profile(profile); },
                        "pool stacks must be in [1, 16]");
    profile = pooled_profile(false, false);
    profile.pools[0].page_bytes = 4096;
    check_profile_error([&] { hbfsim::validate_profile(profile); },
                        "pool page_bytes must equal the profile page_bytes");
    profile = pooled_profile(false, false);
    profile.pools[0].read_latency_ns = 0;
    check_profile_error([&] { hbfsim::validate_profile(profile); },
                        "pool read_latency_ns must be greater than zero");
    profile = base_profile();
    profile.arch_hbm_cache = hbfsim::HbmCacheProfile{
        .bytes = 16384 * 4, .page_bytes = 16384, .ways = 4,
        .policy = arch::ReplacementPolicy::Clock, .seed = 0};
    check_profile_error([&] { hbfsim::validate_profile(profile); },
                        "hbm_cache requires pools");
    profile = base_profile();
    profile.charge_filter = hbfsim::ChargeFilter::PerLaunchPage;
    check_profile_error([&] { hbfsim::validate_profile(profile); },
                        "charge_filter requires pools");
    profile = pooled_profile(false, true);
    profile.charge_filter_slots = 48;
    check_profile_error([&] { hbfsim::validate_profile(profile); },
                        "charge_filter_slots must be a power of two of at least 4");
    profile = pooled_profile(true, false);
    profile.pools[0].hbm_cached = false;
    check_profile_error([&] { hbfsim::validate_profile(profile); },
                        "hbm_cache requires at least one hbm_cached pool");
    profile = pooled_profile(false, false);
    profile.default_pool = 5;
    check_profile_error([&] { hbfsim::validate_profile(profile); },
                        "default_pool refers to an unknown pool id");

    auto tuned = base_profile();
    tuned.page_bytes = 4096;
    tuned.capacity_bytes = 1099511627776ULL;
    tuned.empirical_vmem = hbfsim::EmpiricalVmemProfile{};
    auto pool = hbf_pool(0);
    pool.page_bytes = 4096;
    tuned.pools.push_back(pool);
    check_profile_error([&] { hbfsim::validate_profile(tuned); },
                        "pools cannot be combined with empirical_vmem");
}

}  // namespace

int main()
{
    test_transfer_and_service();
    test_tail_reservation();
    test_tail_reservation_threads();
    test_tail_reservation_loop_free();
    test_tail_reservation_threads_earliest();
    test_pool_schedule();
    test_batches_agree_across_pools();
    test_pool_selection();
    test_table_classification();
    test_tag_clock();
    test_tag_inflight();
    test_tag_random_deterministic();
    test_tag_epochs();
    test_tag_threads();
    test_access_uncached();
    test_access_cached();
    test_access_cache_eviction_counts();
    test_access_uncached_pool_with_cache();
    test_access_filter();
    test_access_filter_and_cache();
    test_prefetch();
    test_layout_and_abi();
    test_profile_parsing();
    test_interleaved_tsv();
    test_profile_rejections();
    if (failures != 0) {
        std::cerr << failures << " arch_pool check(s) failed\n";
        return 1;
    }
    std::cout << "arch_pool tests passed\n";
    return 0;
}
