// Numbers of launches from a CUDA graph (include/hbfsim/graph_launches.hpp).
#include <hbfsim/fast_settle.hpp>
#include <hbfsim/graph_launches.hpp>

#include <cstdio>
#include <memory>
#include <set>

namespace gl = hbfsim::graph_launches;
namespace fs = hbfsim::fast_settle;

namespace {
int failures = 0;
#define CHECK(x) do { if (!(x)) { ++failures; std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); } } while (0)

// What the numbering node does at a replay.
void replay(gl::Table& t, std::uint32_t graph)
{
    const auto& n = t.graphs[graph];
    const auto turn = gl::take_turn(t.sequence, n.count);
    t.sequence = turn.sequence;
    t.restarts += turn.restarted;
    for (std::uint32_t i = 0; i < n.count; ++i)
        t.entries[gl::index_of(n.first + i)] = gl::entry_of(n.first + i, turn.first + i);
}
}  // namespace

int main()
{
    auto table = std::make_unique<gl::Table>();
    const auto number = [&](std::uint64_t gridid, std::uint64_t last) {
        return gl::launch_number(gridid, last, [&](std::uint32_t i) { return table->entries[i]; });
    };
    // Without a graph every launch is its %gridid, and no entry is read.
    CHECK(gl::launch_number(1, 0, [](std::uint32_t) -> std::uint64_t { throw 1; }) == 1);

    // Two graphs, the second across the end of the table.
    table->graphs[0] = {100, 5, 0};
    table->graphs[1] = {gl::kEntries * 3ULL - 2, 4, 0};
    const std::uint64_t last = gl::kEntries * 3ULL + 2;
    std::set<std::uint64_t> numbers;
    std::set<std::uint32_t> epochs;
    std::size_t launches = 0;
    for (int r = 0; r < 50; ++r) {
        for (const std::uint32_t g : {0U, 1U}) {
            replay(*table, g);
            std::uint64_t before = 0;
            for (std::uint32_t i = 0; i < table->graphs[g].count; ++i, ++launches) {
                const auto n = number(table->graphs[g].first + i, last);
                CHECK(n > before);
                before = n;
                numbers.insert(n);
                epochs.insert(fs::epoch_of(n));
            }
        }
        // Launches by the application, one of them submitted before the graphs were made.
        for (const std::uint64_t eager : {std::uint64_t{99}, last + 1 + r}) {
            CHECK(number(eager, last) == eager);
        }
    }
    CHECK(numbers.size() == launches && epochs.size() == launches);

    // The end of the numbers.
    CHECK(gl::take_turn(0, 10).first == gl::kFirstNumber && !gl::take_turn(0, 10).restarted);
    const auto full = gl::take_turn(gl::kNumbers - 10, 10);
    CHECK(full.first == gl::kFirstNumber + gl::kNumbers - 10 && full.sequence == gl::kNumbers && !full.restarted);
    CHECK(gl::take_turn(full.sequence, 3).restarted && gl::take_turn(full.sequence, 3).first == gl::kFirstNumber);
    const auto across = gl::take_turn(gl::kNumbers - 9, 10);
    CHECK(across.first == gl::kFirstNumber && across.sequence == gl::kNumbers + 10 && across.restarted);
    CHECK(fs::epoch_of(gl::kFirstNumber + gl::kNumbers - 1) < fs::kNever);
    CHECK(fs::epoch_of(gl::kFirstNumber) > fs::epoch_of(gl::kFirstNumber - 1));

    // Epochs of graph launches have their own slots of the critical wait.
    CHECK(fs::wait_slot(fs::epoch_of(5)) != fs::wait_slot(fs::epoch_of(gl::kFirstNumber + 5)));
    for (std::uint64_t i = 0; i < 100; ++i) {
        CHECK(fs::wait_slot(fs::epoch_of(i)) < fs::kWaitLaunches / 2);
        const auto slot = fs::wait_slot(fs::epoch_of(gl::kFirstNumber + i));
        CHECK(slot >= fs::kWaitLaunches / 2 && slot < fs::kWaitLaunches);
    }

    CHECK(!gl::share_entries({10, 5, 0}, {15, 5, 0}) && gl::share_entries({10, 6, 0}, {15, 5, 0}));
    CHECK(gl::share_entries({15, 5, 0}, {10, 6, 0}) && gl::share_entries({10, 5, 0}, {gl::kEntries + 12ULL, 1, 0}));
    CHECK(gl::share_entries({gl::kEntries - 2ULL, 4, 0}, {gl::kEntries * 2ULL, 1, 0}));
    CHECK(!gl::share_entries({gl::kEntries - 2ULL, 4, 0}, {gl::kEntries * 2ULL + 2, 1, 0}));
    if (failures == 0) std::puts("graph_launches: pass");
    return failures == 0 ? 0 : 1;
}
