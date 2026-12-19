// CPU tests of the read-latency provider of FAST settle mode
// (include/hbfsim/fast_latency.hpp, include/hbfsim/fast_latency_config.hpp):
// the packed per-thread accumulator, the page -> latency-class mapping, the
// fixed provider (same delay as the old count x page-service rule), the model
// provider's per-class entries, the double-buffered table update, and the
// time-varying sources (schedule, thermal level).
#include <hbfsim/arch_pool.hpp>
#include <hbfsim/fast_latency.hpp>
#include <hbfsim/fast_latency_config.hpp>
#include <hbfsim/fast_settle.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <unistd.h>

#define CHECK(condition)                                                       \
    do {                                                                       \
        if (!(condition)) {                                                    \
            std::fprintf(stderr, "CHECK failed at line %d: %s\n", __LINE__,    \
                         #condition);                                          \
            std::exit(1);                                                      \
        }                                                                      \
    } while (false)

namespace {

namespace fl = hbfsim::fast_latency;
namespace fs = hbfsim::fast_settle;
using hbfsim::arch::ArchPoolTable;

ArchPoolTable a3_table()
{
    ArchPoolTable table{};
    table.magic = hbfsim::arch::kTableMagic;
    table.version = hbfsim::arch::kTableVersion;
    table.table_bytes = sizeof(ArchPoolTable);
    table.pool_count = 1;
    table.flags = hbfsim::arch::kTableFilterEnabled;
    auto& pool = table.pools[0];
    pool.read_latency_ns = 20'000;
    pool.program_latency_ns = 100'000;
    pool.bandwidth_bytes_per_s = 1'536'000'000'000ULL;
    pool.stacks = 1;
    pool.page_bytes = 4096;
    pool.kind = static_cast<std::uint32_t>(hbfsim::arch::PoolKind::Hbf);
    pool.flags = hbfsim::arch::kPoolPresent;
    return table;
}

fs::Descriptor a3_descriptor(std::uint32_t time_scale)
{
    const auto table = a3_table();
    const std::vector<fs::RangeSpan> ranges{{0x10000000, 4096ULL * 4096, 1, 4096, 0}};
    const auto plan = fs::plan_page_states(ranges.data(), ranges.size(), table,
                                           fs::kMaxStatePages);
    CHECK(plan.ok);
    fs::Descriptor d{};
    CHECK(fs::describe(d, plan, table, time_scale, 1'000'000'000ULL, fs::Mode::Apply, 7, 0x1000));
    return d;
}

// A thread's accumulator holds its first touches (chain) and the sum of their
// latencies in one 64-bit word; a first touch adds one table entry.
void packed_accumulator()
{
    const auto e5 = fl::entry(5'000);
    const auto e20 = fl::entry(20'000);
    CHECK(fl::chain_of(e5) == 1 && fl::latency_of(e5) == 5'000);
    std::uint64_t acc = 0;
    for (int i = 0; i < 2; ++i) acc += e5 + e20;  // 5, 20, 5, 20 us
    CHECK(fl::chain_of(acc) == 4);
    CHECK(fl::latency_of(acc) == 50'000);
    // Latencies saturate at the field width instead of spilling into the chain.
    CHECK(fl::latency_of(fl::entry(~0ULL)) == fl::kLatencyMask);
    CHECK(fl::chain_of(fl::entry(~0ULL)) == 1);
}

// The selector word the host publishes carries the epoch, the active buffer,
// the class shift and the class count; a page's class is
// (hull page index >> shift) & (classes - 1).
void selector_and_classes()
{
    const auto selector = fl::make_selector(3, 1, 2, 4);
    CHECK(fl::epoch_of_selector(selector) == 3);
    CHECK(fl::buffer_of_selector(selector) == 1);
    const auto word = fl::class_word(selector);
    for (std::uint64_t page = 0; page < 64; ++page) {
        CHECK(fl::class_of(page, word) == ((page >> 2) & 3));
        CHECK(fl::entry_index(page, word) == fl::kMaxClasses + ((page >> 2) & 3));
    }
    const auto one = fl::class_word(fl::make_selector(1, 0, 0, 1));
    for (std::uint64_t page = 0; page < 64; ++page) CHECK(fl::entry_index(page, one) == 0);
    CHECK(fl::valid_classes(1) && fl::valid_classes(2) && fl::valid_classes(256));
    CHECK(!fl::valid_classes(0) && !fl::valid_classes(3) && !fl::valid_classes(512));
}

// Fixed provider: one class whose entry is the pool's page service, so the
// launch delay equals the old rule (chain x page service) exactly.
void fixed_provider_equals_old_rule()
{
    for (std::uint32_t scale : {1U, 3U}) {
        const auto table = a3_table();
        const auto d = a3_descriptor(scale);
        const auto entries = fl::fixed_entries(table.pools[0], scale);
        CHECK(entries.size() == 1);
        CHECK(fl::latency_of(entries[0]) == d.page_service_ns);
        for (std::uint64_t chain : {0ULL, 1ULL, 4ULL, 12ULL}) {
            for (std::uint64_t pages : {1ULL, 24'576ULL, 196'608ULL}) {
                std::uint64_t acc = 0;
                for (std::uint64_t i = 0; i < chain; ++i) acc += entries[0];
                CHECK(fs::settle_delay_latency_ns(d, pages, fl::latency_of(acc)) ==
                      fs::settle_delay_ns(d, pages, chain));
            }
        }
    }
}

// Model provider: one entry per class, each the page service of the pool with
// that class's read latency (max(tR, transfer) + link), times the time scale.
void model_entries_follow_the_class_latency()
{
    const auto table = a3_table();
    const auto e = fl::service_entries(table.pools[0], 2, {5'000, 20'000, 1});
    CHECK(e.size() == 3);
    CHECK(fl::latency_of(e[0]) == 10'000);
    CHECK(fl::latency_of(e[1]) == 40'000);
    // tR below the transfer time: the transfer bounds the service (3 ns per
    // 4 KiB page at 1.536 TB/s), times the scale.
    CHECK(fl::latency_of(e[2]) == 6);
    CHECK(fl::chain_of(e[0]) == 1 && fl::chain_of(e[2]) == 1);
    // Alternating 5/20 us pages, a thread touching 4 of them: 50 us, where
    // the old rule (4 x the pool's 20 us) would give 80 us.
    const auto f = fl::service_entries(table.pools[0], 1, {5'000, 20'000});
    const auto word = fl::class_word(fl::make_selector(1, 0, 0, 2));
    std::uint64_t acc = 0;
    for (std::uint64_t page = 8; page < 12; ++page) acc += f[fl::class_of(page, word)];
    CHECK(fl::latency_of(acc) == 50'000);
    const auto d = a3_descriptor(1);
    CHECK(fs::settle_delay_latency_ns(d, 4, fl::latency_of(acc)) == 50'000);
    CHECK(fs::settle_delay_ns(d, 4, 4) == 80'000);
}

// The table lives in device memory; the host writes it through a writer.
// This fake records the writes so the test can check their order and the
// table image.
struct FakeMemory final : fl::TableWriter {
    fl::Tables image{};
    std::vector<std::pair<std::size_t, std::size_t>> writes;  // (offset, bytes)
    bool fail{false};
    bool write(std::size_t offset, const void* data, std::size_t bytes) override
    {
        if (fail) return false;
        writes.emplace_back(offset, bytes);
        std::memcpy(reinterpret_cast<std::byte*>(&image) + offset, data, bytes);
        return true;
    }
};

// Double buffer + epoch: a publish writes the buffer the current selector
// does not name, then the selector (one 64-bit word); a launch that read the
// old selector keeps reading an unchanged buffer until the publish after next.
void publisher_double_buffer()
{
    FakeMemory memory;
    fl::Publisher publisher;
    const std::vector<std::uint64_t> a{fl::entry(5'000), fl::entry(20'000)};
    const std::vector<std::uint64_t> b{fl::entry(7'000), fl::entry(9'000)};
    const std::vector<std::uint64_t> c{fl::entry(1'000), fl::entry(2'000)};
    CHECK(publisher.publish(memory, a, 0));
    const auto s1 = memory.image.selector;
    CHECK(fl::epoch_of_selector(s1) == 1);
    // The entries are written before the selector.
    CHECK(!memory.writes.empty());
    CHECK(memory.writes.back().first == offsetof(fl::Tables, selector));
    CHECK(memory.writes.back().second == sizeof(std::uint64_t));
    for (std::size_t i = 0; i + 1 < memory.writes.size(); ++i)
        CHECK(memory.writes[i].first >= offsetof(fl::Tables, entries));
    const auto b1 = fl::buffer_of_selector(s1);
    CHECK(memory.image.entries[b1][0] == a[0] && memory.image.entries[b1][1] == a[1]);
    CHECK(memory.image.updates == 1);

    CHECK(publisher.publish(memory, b, 0));
    const auto s2 = memory.image.selector;
    CHECK(fl::epoch_of_selector(s2) == 2);
    CHECK(fl::buffer_of_selector(s2) != b1);
    // A launch still holding s1 reads a unchanged.
    CHECK(memory.image.entries[b1][0] == a[0] && memory.image.entries[b1][1] == a[1]);
    CHECK(memory.image.entries[fl::buffer_of_selector(s2)][1] == b[1]);

    CHECK(publisher.publish(memory, c, 1));
    const auto s3 = memory.image.selector;
    CHECK(fl::epoch_of_selector(s3) == 3 && fl::buffer_of_selector(s3) == b1);
    CHECK(fl::class_word(s3) == fl::class_word(fl::make_selector(3, b1, 1, 2)));
    CHECK(memory.image.updates == 3);

    // Invalid tables are refused without writing anything.
    const auto before = memory.writes.size();
    CHECK(!publisher.publish(memory, {fl::entry(1), fl::entry(2), fl::entry(3)}, 0));
    CHECK(!publisher.publish(memory, {}, 0));
    CHECK(!publisher.publish(memory, a, 40));
    CHECK(memory.writes.size() == before);
    CHECK(memory.image.selector == s3);
    // A failed write leaves the published selector as it was.
    memory.fail = true;
    CHECK(!publisher.publish(memory, b, 0));
    CHECK(memory.image.selector == s3);
}

// Schedule source: step i holds from i x period; after the last step it
// repeats from the first (repeat) or holds the last.
void schedule_source()
{
    fl::ScheduleSource repeat{1'000'000'000ULL, {{5'000, 20'000}, {20'000, 5'000}}, true};
    CHECK(repeat.at(0) == (std::vector<std::uint64_t>{5'000, 20'000}));
    CHECK(repeat.at(999'999'999ULL) == (std::vector<std::uint64_t>{5'000, 20'000}));
    CHECK(repeat.at(1'500'000'000ULL) == (std::vector<std::uint64_t>{20'000, 5'000}));
    CHECK(repeat.at(2'500'000'000ULL) == (std::vector<std::uint64_t>{5'000, 20'000}));
    fl::ScheduleSource hold{1'000'000'000ULL, {{5'000}, {20'000}}, false};
    CHECK(hold.at(7'000'000'000ULL) == (std::vector<std::uint64_t>{20'000}));
}

// Thermal level source: the derating level of the eq3 thermal observer
// (0 below light_k, 1 from light_k, 2 from severe_k, 3 from shutdown_k)
// scales every class's read latency by that level's multiplier.
void thermal_level_source()
{
    fl::ThermalLevelSource source{{20'000, 4'000}, 358.15, 368.15, 378.15, {1.0, 1.5, 3.0, 10.0}};
    CHECK(source.level(300.0) == 0);
    CHECK(source.level(358.15) == 1);
    CHECK(source.level(370.0) == 2);
    CHECK(source.level(400.0) == 3);
    CHECK(source.at(300.0) == (std::vector<std::uint64_t>{20'000, 4'000}));
    CHECK(source.at(360.0) == (std::vector<std::uint64_t>{30'000, 6'000}));
    CHECK(source.at(370.0) == (std::vector<std::uint64_t>{60'000, 12'000}));
    CHECK(source.at(380.0) == (std::vector<std::uint64_t>{200'000, 40'000}));
}

void config_parsing()
{
    const auto fixed = fl::parse_config(R"({"provider":"fixed"})");
    CHECK(fixed.provider == fl::Provider::Fixed);
    const auto stat = fl::parse_config(
        R"({"provider":"model","source":"static","classes":2,"class_shift":0,"read_latency_ns":[5000,20000]})");
    CHECK(stat.provider == fl::Provider::Model && stat.source == fl::Source::Static);
    CHECK(stat.classes == 2 && stat.class_shift == 0);
    CHECK(stat.read_latency_ns == (std::vector<std::uint64_t>{5'000, 20'000}));
    const auto sched = fl::parse_config(
        R"({"provider":"model","source":"schedule","classes":1,"period_ms":250,
            "steps":[[5000],[20000]],"repeat":false})");
    CHECK(sched.source == fl::Source::Schedule && sched.period_ns == 250'000'000ULL);
    CHECK(sched.steps.size() == 2 && sched.steps[1][0] == 20'000 && !sched.repeat);
    CHECK(sched.read_latency_ns == (std::vector<std::uint64_t>{5'000}));  // first step
    const auto thermal = fl::parse_config(
        R"({"provider":"model","source":"thermal","classes":1,"period_ms":1000,
            "read_latency_ns":[20000],"temperature_file":"/tmp/t",
            "light_k":358.15,"severe_k":368.15,"shutdown_k":378.15,"multiplier":[1,1.5,3,10]})");
    CHECK(thermal.source == fl::Source::Thermal && thermal.temperature_file == "/tmp/t");
    CHECK(thermal.multiplier[3] == 10.0 && thermal.light_k == 358.15);
    for (const char* bad : {
             R"({"provider":"other"})",
             R"({"provider":"model","source":"static","classes":3,"read_latency_ns":[1,2,3]})",
             R"({"provider":"model","source":"static","classes":2,"read_latency_ns":[1]})",
             R"({"provider":"model","source":"schedule","classes":1,"period_ms":0,"steps":[[1]]})",
             R"({"provider":"model","source":"thermal","classes":1,"read_latency_ns":[1],"temperature_file":"x","light_k":10,"severe_k":5,"shutdown_k":20,"multiplier":[1,1,1,1]})",
             R"({"provider":"model","source":"static","classes":1,"read_latency_ns":[1],"unknown":1})"}) {
        bool threw = false;
        try {
            (void)fl::parse_config(bad);
        } catch (const std::exception&) {
            threw = true;
        }
        CHECK(threw);
    }
}

// Which configuration a run gets: HBFSIM_FAST_LATENCY_CONFIG (a JSON file)
// before the profile's pool key read_latency_provider, before the fixed
// default; HBFSIM_FAST_LATENCY_PROVIDER=fixed forces the fixed provider.
void config_choice()
{
    const std::string profile_model =
        R"({"provider":"model","source":"static","classes":2,"read_latency_ns":[5000,20000]})";
    CHECK(fl::choose_config(nullptr, nullptr, "").provider == fl::Provider::Fixed);
    CHECK(fl::choose_config(nullptr, nullptr, profile_model).classes == 2);
    CHECK(fl::choose_config("fixed", nullptr, profile_model).provider == fl::Provider::Fixed);
    char path[] = "/tmp/hbfsim-latency-config-XXXXXX";
    const int fd = mkstemp(path);
    CHECK(fd >= 0);
    const std::string file_text =
        R"({"provider":"model","source":"static","classes":4,"class_shift":1,"read_latency_ns":[1,2,3,4]})";
    CHECK(write(fd, file_text.data(), file_text.size()) == static_cast<ssize_t>(file_text.size()));
    close(fd);
    const auto from_file = fl::choose_config(nullptr, path, profile_model);
    CHECK(from_file.classes == 4 && from_file.class_shift == 1);
    CHECK(fl::choose_config("model", path, "").classes == 4);
    bool threw = false;
    try {
        (void)fl::choose_config("model", nullptr, "");  // model without any table
    } catch (const std::exception&) {
        threw = true;
    }
    CHECK(threw);
    threw = false;
    try {
        (void)fl::choose_config("bogus", nullptr, "");
    } catch (const std::exception&) {
        threw = true;
    }
    CHECK(threw);
    unlink(path);
}

// The per-class read latencies the host publishes at a given time: static
// and api tables do not change; a schedule follows its steps; the thermal
// source scales by the level of the temperature read from its file (kelvin,
// first number in the file).
void model_latencies_over_time()
{
    const auto sched = fl::parse_config(
        R"({"provider":"model","source":"schedule","classes":1,"period_ms":10,"steps":[[5000],[20000]]})");
    CHECK(fl::model_read_latency(sched, 0, 0.0) == (std::vector<std::uint64_t>{5'000}));
    CHECK(fl::model_read_latency(sched, 15'000'000ULL, 0.0) == (std::vector<std::uint64_t>{20'000}));
    CHECK(fl::model_read_latency(sched, 25'000'000ULL, 0.0) == (std::vector<std::uint64_t>{5'000}));
    const auto thermal = fl::parse_config(
        R"({"provider":"model","source":"thermal","classes":1,"period_ms":1000,"read_latency_ns":[20000],
            "temperature_file":"x","light_k":358.15,"severe_k":368.15,"shutdown_k":378.15,"multiplier":[1,1.5,3,10]})");
    CHECK(fl::model_read_latency(thermal, 0, 300.0) == (std::vector<std::uint64_t>{20'000}));
    CHECK(fl::model_read_latency(thermal, 0, 370.0) == (std::vector<std::uint64_t>{60'000}));
    char path[] = "/tmp/hbfsim-temperature-XXXXXX";
    const int fd = mkstemp(path);
    CHECK(fd >= 0);
    const std::string text = "361.5\n";
    CHECK(write(fd, text.data(), text.size()) == static_cast<ssize_t>(text.size()));
    close(fd);
    CHECK(fl::read_temperature_k(path) == 361.5);
    unlink(path);
    CHECK(std::isnan(fl::read_temperature_k("/nonexistent/hbfsim-temperature")));
}

}  // namespace

int main()
{
    packed_accumulator();
    selector_and_classes();
    fixed_provider_equals_old_rule();
    model_entries_follow_the_class_latency();
    publisher_double_buffer();
    schedule_source();
    thermal_level_source();
    config_parsing();
    config_choice();
    model_latencies_over_time();
    std::puts("fast_latency: all checks passed");
    return 0;
}
