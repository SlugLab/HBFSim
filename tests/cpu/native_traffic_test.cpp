// Reads of pages that an interleaved stack keeps in HBM (pool key native_traffic): the profile key, the page
// directory's mark, and the queue parameters that the in-kernel wait gets for them.
#include <hbfsim/arch_pool.hpp>
#include <hbfsim/fast_settle.hpp>
#include <hbfsim/profile.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

#define CHECK(condition)                                                                        \
    do {                                                                                        \
        if (!(condition)) {                                                                     \
            std::fprintf(stderr, "CHECK failed at line %d: %s\n", __LINE__, #condition);        \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (false)

namespace {
namespace fs = hbfsim::fast_settle;
namespace arch = hbfsim::arch;

// The checked-in interleaved profile with native_traffic set to 'mode' and 'share' of the bandwidth for HBM.
hbfsim::Profile profile(const std::string& mode, const std::string& share = "0.5")
{
    std::ifstream in("configs/profiles/arch/a4-interleaved.json");
    std::string text{std::istreambuf_iterator<char>(in), {}};
    const std::string key = "\"native_tsv_utilization\": ";
    const auto at = text.find(key);
    CHECK(at != std::string::npos);
    const auto end = text.find_first_of(",}\n", at + key.size());
    text.replace(at, end - at, key + share + (mode.empty() ? "" : ", \"native_traffic\": \"" + mode + "\""));
    const auto path = std::filesystem::temp_directory_path() / ("native-traffic-" + std::to_string(getpid()) + ".json");
    std::ofstream(path) << text;
    try {
        auto loaded = hbfsim::load_profile(path);
        std::filesystem::remove(path);
        return loaded;
    } catch (...) {
        std::filesystem::remove(path);
        throw;
    }
}

bool refused(const std::string& mode, const std::string& share = "0.5")
{
    try {
        (void)profile(mode, share);
        return false;
    } catch (const hbfsim::ProfileError&) {
        return true;
    }
}

fs::WaitView view(const hbfsim::Profile& p, bool native_range = true)
{
    auto table = hbfsim::make_arch_pool_image(p, 1, 0).table;
    // 16 pages in HBF, then 8 in HBM.
    std::vector<fs::RangeSpan> spans{{1 << 20, 16 * 4096, 1, 4096, 0, 0, false}};
    if (native_range) spans.push_back({(1 << 20) + 16 * 4096, 8 * 4096, 1, 4096, 0, 16 * 4096, true});
    const auto plan = fs::plan_page_states(spans.data(), spans.size(), table, fs::kMaxStatePages);
    CHECK(plan.ok && plan.registered.size() == spans.size());
    fs::Descriptor d{};
    CHECK(fs::describe(d, plan, table, 1, 1, fs::Mode::Apply, 1, 1));
    d.directory = 1;
    return fs::wait_view(d, {.banks = true,
                             .native = plan.native,
                             .native_ps = hbfsim::native_stack_ps(p.pools[0]),
                             .native_shared = p.pools[0].native_traffic == hbfsim::NativeTraffic::Borrow});
}
}  // namespace

int main()
{
    // The key is optional; it needs stacks that HBM and HBF share, and a share for HBM to hold it to.
    CHECK(profile("").pools[0].native_traffic == hbfsim::NativeTraffic::None);
    CHECK(refused("half") && refused("reserve", "0.0"));
    CHECK(!refused("count", "0.0") && !refused("borrow", "0.0"));

    // HBF keeps its share, except when either side may take what the other leaves.
    const auto bandwidth = [](const hbfsim::Profile& p) {
        return hbfsim::make_arch_pool_image(p, 1, 0).table.pools[0].bandwidth_bytes_per_s;
    };
    CHECK(bandwidth(profile("")) == 768'000'000'000ULL && bandwidth(profile("count")) == 768'000'000'000ULL);
    CHECK(bandwidth(profile("reserve")) == 768'000'000'000ULL && bandwidth(profile("borrow")) == 1'536'000'000'000ULL);

    // One 4 KiB HBM page on one of eight stacks: 0 = not charged.
    CHECK(hbfsim::native_stack_ps(profile("").pools[0]) == 0 && hbfsim::native_stack_ps(profile("count").pools[0]) == 0);
    CHECK(hbfsim::native_stack_ps(profile("reserve").pools[0]) == 42'667);
    CHECK(hbfsim::native_stack_ps(profile("reserve", "0.75").pools[0]) == 28'445);
    CHECK(hbfsim::native_stack_ps(profile("borrow").pools[0]) == 21'334);

    // The directory marks HBM pages and nothing else changes in a word.
    const auto hbf = fs::directory_image({0, 8, 24, false}, 8), hbm = fs::directory_image({0, 8, 24, true}, 8);
    for (std::size_t i = 0; i < 8; ++i) {
        CHECK((hbf[i] & arch::kDirectoryNative) == 0 && hbm[i] == (hbf[i] | arch::kDirectoryNative));
        CHECK(arch::directory_page(hbm[i]) == 24 + i && arch::directory_stack(hbm[i]) == i);
    }

    // A run without the option has the view it had before.
    const auto plain = view(profile(""), false);
    CHECK((plain.needs & fs::kWaitNeedsNative) == 0 && plain.native_turn == 0 && plain.reserved1 == 0);
    const auto count = view(profile("count")), reserve = view(profile("reserve")), borrow = view(profile("borrow"));
    for (const auto& v : {count, reserve, borrow}) {
        CHECK((v.needs & fs::kWaitNeedsNative) != 0 && (v.needs & fs::kWaitNeedsStacks) != 0 && v.reserved1 == 0);
    }
    // Their lines are noted behind the directory: 24 pages, a word for each, then two arrays as long.
    CHECK(plain.native_lines == 0 && count.native_lines == count.directory + 24 * 8);
    CHECK(count.stack_turn == plain.stack_turn && count.native_turn == 0);
    // Fixed shares: a queue of its own beside that of HBF, at the same speed here.
    // Its words are many, since the parts of pages come from all blocks at once, and hold the share together.
    CHECK(reserve.stack_turn == plain.stack_turn && reserve.native_word == 8);
    CHECK(reserve.native_shift == 4 && reserve.native_line_shift == 2);
    // Per word times words: the same time for a page, to a thousandth.
    const auto page = [](std::uint32_t turn, std::uint32_t shift) { return static_cast<double>(turn) / (1U << shift); };
    CHECK(std::abs(page(reserve.native_turn, reserve.native_shift) / page(reserve.stack_turn, reserve.stack_shift) - 1) < 1e-3);
    CHECK(count.native_shift == reserve.native_shift && count.native_line_shift == reserve.native_line_shift);
    // Borrowing: one queue per stack at the whole bandwidth.
    CHECK(borrow.native_turn == borrow.stack_turn && borrow.native_word == 0);
    CHECK(borrow.native_shift == borrow.stack_shift && borrow.native_line_shift == borrow.stack_shift);
    CHECK((borrow.stack_turn >> borrow.stack_shift) * 2 >= (plain.stack_turn >> plain.stack_shift) - 1 &&
          (borrow.stack_turn >> borrow.stack_shift) < (plain.stack_turn >> plain.stack_shift));

    // HBM pages need stacks that carry both kinds of traffic.
    auto table = hbfsim::make_arch_pool_image(profile("count"), 1, 0).table;
    table.pools[0].flags &= ~arch::kPoolInterleaved;
    const fs::RangeSpan span{1 << 20, 4096, 1, 4096, 0, 0, true};
    CHECK(!fs::plan_page_states(&span, 1, table, fs::kMaxStatePages).ok);
    std::puts("native_traffic_test passed");
}
