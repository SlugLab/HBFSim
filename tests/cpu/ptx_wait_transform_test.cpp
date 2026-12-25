// PTX pass, the default in-kernel wait (TransformRequest::fast_wait,
// src/ptxpass_hbf/wait_emit.hpp). A copy site compares its page with the last
// page it read and touches no memory; the commit group issues the claims; the
// cp.async.wait_group that completes a group, or the first use of an ordinary
// load, waits. The kernel calls no function.
#include "transform.hpp"
#include "wait_emit.hpp"

#include <hbfsim/fast_settle.hpp>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <memory>
#include <string>

#define CHECK(condition)                                                                        \
    do {                                                                                        \
        if (!(condition)) {                                                                     \
            std::fprintf(stderr, "CHECK failed at line %d: %s\n", __LINE__, #condition);        \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (false)

namespace {

std::size_t count(const std::string& text, const std::string& needle)
{
    std::size_t n = 0;
    for (auto at = text.find(needle); at != std::string::npos; at = text.find(needle, at + needle.size())) ++n;
    return n;
}

// Triton's pipeline in small: two copies per commit group, a loop that waits
// for the group before the last, and an ordinary load used two lines later.
const std::string kPipeline = R"(.version 9.0
.target sm_120
.address_size 64

.visible .entry pipe_kernel(
	.param .u64 pipe_kernel_param_0,
	.param .u64 pipe_kernel_param_1
)
.reqntid 128
{
	.reg .pred 	%p<4>;
	.reg .b32 	%r<40>;
	.reg .b64 	%rd<20>;
	.shared .align 16 .b8 smem[4096];

	ld.param.u64 	%rd1, [pipe_kernel_param_0];
	ld.param.u64 	%rd2, [pipe_kernel_param_1];
	mov.u32 	%r2, smem;
	mov.u32 	%r3, 16;
	add.s64 	%rd3, %rd1, 4096;
	cp.async.cg.shared.global [ %r2 + 0 ], [ %rd1 + 0 ], 0x10, %r3;
	cp.async.cg.shared.global [ %r2 + 0 ], [ %rd3 + 0 ], 0x10, %r3;
	cp.async.commit_group;
	mov.u32 	%r4, 0;
$L__BB0_1:
	cp.async.wait_group 	1;
	bar.sync 	0;
	ld.shared.u32 	%r5, [%r2];
	add.s32 	%r4, %r4, %r5;
	add.s64 	%rd1, %rd1, 8192;
	cp.async.cg.shared.global [ %r2 + 0 ], [ %rd1 + 0 ], 0x10, %r3;
	cp.async.commit_group;
	setp.lt.s32 	%p1, %r4, 100;
	@%p1 bra 	$L__BB0_1;
	cp.async.wait_group 	0;
	ld.global.u32 	%r20, [%rd2];
	add.s32 	%r21, %r4, 1;
	add.s32 	%r22, %r20, %r21;
	st.global.u32 	[%rd2+4], %r22;
	ret;
}
)";

hbfsim::ptx::TransformRequest request_for(const std::string& ptx)
{
    hbfsim::ptx::TransformRequest request{};
    request.full_ptx = ptx;
    request.fast_settle = true;
    request.fast_wait = true;
    request.fast_wait_or_slack = true;
    return request;
}

std::string entry_of(const std::string& ptx, const std::string& name)
{
    const auto begin = ptx.find(".entry " + name);
    CHECK(begin != std::string::npos);
    const auto end = ptx.find("\n}\n", begin);
    CHECK(end != std::string::npos);
    return ptx.substr(begin, end - begin);
}

std::string replaced(std::string text, const std::string& from, const std::string& to)
{
    const auto at = text.find(from);
    CHECK(at != std::string::npos);
    return text.replace(at, from.size(), to);
}

void check_view()
{
    namespace fs = hbfsim::fast_settle;
    namespace arch = hbfsim::arch;
    fs::Descriptor d{};
    d.magic = fs::kDescriptorMagic;
    d.generation = 7;
    d.hull_begin = 0x7f0000400000ULL;
    d.hull_pages = 1000;
    d.page_states = 0x1000;
    d.page_shift = 12;
    d.stacks = 1;
    d.sense_ns = 20'000;
    d.page_service_ns = 20'003;
    d.stack_transfer_ps = 2'667;  // 4 KiB at 1.536 TB/s
    const auto view = [&](fs::WaitRun run = {}) {
        run.area = 0x2000;
        run.timing = 0x3000;
        return fs::wait_view(d, run);
    };
    const auto v = view({.zero_injected = true});
    CHECK(v.states == 0x1000 && v.area == 0x2000 && v.timing == 0x3000);
    CHECK(v.first_page == 0xf0000400U && v.pages == 1000 && v.page_shift == 12 && v.needs == 0);
    // The turn holds the transfer: the service is the sense latency alone.
    CHECK(v.shared == 0 && view({.shared = true}).shared == 1 && view({.shared = true}).needs == fs::kWaitNeedsLink);
    CHECK(v.service == 2'500 && v.transfer == 3 && v.zero_injected == 1 && v.table == 0 && v.generation == 7);
    // 32 words, each with a 32nd of the bandwidth: 85.3 ns per page. A run
    // without waits leaves the queue as it is.
    CHECK(v.turn == 683 && v.word_mask == 31 && v.word_shift == 5 && v.take == 0);
    CHECK(view().take == ~0U && view({.queued = false}).turn == 0);
    // Where a kernel may also read pages that are in HBM, a block must know its
    // pages before it takes a turn.
    CHECK(view().early_turn == 1 && view({.hbm_pages = true}).early_turn == 0);
    // Banks: the specification's cube at 20 us, more where the bandwidth needs
    // them, none for a pool that no such device could be. A bank is busy until
    // its page has left the stack.
    const auto b = view({.banks = true});
    CHECK(b.needs == fs::kWaitNeedsBanks && b.bank_mask == 8'191 && b.bank_hold == 21 && b.bank_leave == 24);
    CHECK(v.bank_mask == 0);
    d.sense_ns = 50'000;
    CHECK(view({.banks = true}).bank_mask == 32'767);
    d.sense_ns = 20'000;
    d.stack_transfer_ps = 1;
    CHECK(view({.banks = true}).bank_mask == 0 && view({.banks = true}).needs == 0);
    d.stack_transfer_ps = 2'667;
    // The same bandwidth over eight stacks: the same queue, and one per stack.
    d.stacks = 8;
    d.stack_transfer_ps = 8 * 2'667;
    CHECK(view().turn == v.turn && view().stack_turn == 0);
    d.interleaved = 1;
    CHECK(view().generation == 0);  // no directory to find the stack in
    d.directory = 0x4000;
    CHECK(view().needs == fs::kWaitNeedsStacks && view().turn == v.turn);
    CHECK(view().stack_turn == v.turn && view().stack_mask == 3 && view().stack_shift == 2);
    // A slow link serves the pool page by page, from one word, and hides the
    // stacks behind it. The round trip belongs to the service.
    d.has_link = 1;
    d.link_transfer_ps = 85'334;  // 48 GB/s
    d.link_rtt_ns = 300;
    d.page_service_ns = 20'000 + 86 + 300;
    CHECK(view().turn == 683 && view().word_mask == 0 && view().stack_turn == 0 && view().needs == 0);
    CHECK(view().service == 2'538 && view().transfer == 86);
    // The HBM cache in front of it.
    arch::TagArrayDesc cache{};
    cache.sets_address = 0x5000;
    cache.entries_address = 0x6000;
    cache.sets = 64;
    cache.ways = 16;
    d.interleaved = 0;
    d.cache = fs::descriptor_cache_word(true, 0);
    CHECK(view().generation == 0);
    const auto c = view({.cache = &cache});
    CHECK(c.needs == fs::kWaitNeedsCache && c.cache_set_count == 64 && c.cache_ways == 16);
    CHECK(c.cache_sets == 0x5000 && c.cache_entries == 0x6000 && c.directory == 0x4000);
    // Memory that the L2 cache does not keep: a request costs its bytes, and
    // reading a page again costs what the profile says.
    d = {};
    d.magic = fs::kDescriptorMagic;
    d.generation = 7;
    d.page_shift = 12;
    d.stacks = 1;
    d.sense_ns = 1'000;
    d.page_service_ns = 1'080;
    d.stack_transfer_ps = 80'000;  // 51.2 GB/s
    fs::RequestBandwidth points{};
    points.every_read = 1;
    points.count = 2;
    points.bytes[0] = 64;
    points.bytes[1] = 128;
    points.stack_transfer_ps[0] = 160'000;
    points.stack_transfer_ps[1] = 80'000;
    points.repeat_milli[0] = 1'000;
    points.repeat_milli[1] = 1'500;
    const auto r = view({.requests = &points});
    CHECK(r.needs == fs::kWaitNeedsReads);
    CHECK(r.read_cost[32] == 640 && r.read_cost[16] == 640);  // 2.5 ns, 2^-8 ns units
    // Two reads together take 2 x 1.5 the time of one: the second takes 2.
    CHECK(r.read_repeat[1] == 256 && r.read_repeat[2] == 512);
    // Ready times wrap: 31 bits of 8 ns units.
    CHECK(fs::ready_after(5, 0x7fffffffU) == 6 && fs::ready_after(0x7fffffffU, 5) == -6);
}

// The queues of the C++ side (prefetch, settle step) on the same words.
struct PlainOps {
    std::uint64_t load64(const std::uint64_t* p) const { return *p; }
    void fetch_max64(std::uint64_t* p, std::uint64_t v) const { *p = *p > v ? *p : v; }
    std::uint64_t fetch_add64(std::uint64_t* p, std::uint64_t v) const { const auto old = *p; *p += v; return old; }
};
// Experts of a tensor that stay in HBM lie in its allocation, unregistered.
void check_partial()
{
    using hbfsim::fast_settle::leaves_pages_out;
    constexpr std::uint64_t mib = 1ULL << 20;
    const auto range = [](std::uint64_t base, std::uint64_t length) {
        return hbfsim::fast_settle::RangeSpan{base, length, 1, 4096, 0};
    };
    // Whole tensors, their blocks rounded up to 2 MiB.
    CHECK(!leaves_pages_out({range(0, 767 * mib), range(1024 * mib, 383 * mib)},
                            {{0, 768 * mib}, {1024 * mib, 384 * mib}}));
    // The second half of one.
    CHECK(leaves_pages_out({range(0, 768 * mib), range(1216 * mib, 192 * mib)},
                           {{0, 768 * mib}, {1024 * mib, 384 * mib}}));
    // One tensor in two ranges.
    CHECK(!leaves_pages_out({range(0, 6 * mib), range(6 * mib, 6 * mib)}, {{0, 12 * mib}, {0, 12 * mib}}));
    CHECK(leaves_pages_out({range(0, 3 * mib), range(6 * mib, 3 * mib)}, {{0, 12 * mib}, {0, 12 * mib}}));
    // An unregistered page inside a tensor is not allocator padding.
    CHECK(leaves_pages_out({range(0, 4 * mib), range(4 * mib + 4096, 4 * mib - 4096)},
                           {{0, 8 * mib}, {0, 8 * mib}}));
    // An allocator can pad both ends of a whole tensor. Neither padding
    // nor an adjacent registration boundary creates a hole in the tensor.
    CHECK(!leaves_pages_out({range(4096, 4 * mib), range(4 * mib + 4096, 4 * mib - 8192)},
                            {{0, 8 * mib}, {0, 8 * mib}}));
    CHECK(!leaves_pages_out({}, {}));
}

void check_queues()
{
    namespace fs = hbfsim::fast_settle;
    auto area = std::make_unique<fs::Area>();
    PlainOps ops;
    fs::QueueShape link{.turn = 683, .word_mask = 0, .word_shift = 0, .service = 2'500, .take = true};
    // One server: pages that arrive together end one transfer apart.
    CHECK(fs::pool_turn(ops, *area, link, 0, 1'000, 0, 1) == 1'086);
    CHECK(fs::pool_turn(ops, *area, link, 3, 1'000, 1, 1) == 1'171);
    CHECK(fs::pool_turn(ops, *area, link, 0, 9'000, 2, 2) == 9'171);
    // A launch of 64 pages behind them.
    CHECK(fs::pool_batch(ops, *area, link, 8, 9'000, 64) == 9'000 + (66 * 683 + 7) / 8);
    // Eight stacks of an eighth of the bandwidth: 64 even pages take as long as
    // on one stack; eight pages of one stack take eight times a page's time.
    area = std::make_unique<fs::Area>();
    fs::QueueShape stacks{.stack_turn = 683, .stack_mask = 3, .stack_shift = 2, .service = 2'500, .take = true};
    CHECK(fs::pool_batch(ops, *area, stacks, 8, 1'000, 64) == 1'171);
    area = std::make_unique<fs::Area>();
    std::uint64_t last = 0;
    for (std::uint32_t i = 0; i < 8; ++i) last = fs::pool_turn(ops, *area, stacks, 5, 1'000, i, 1);
    CHECK(last == 1'171);
    // Two pages of one bank are read one after the other, a third one is not.
    area = std::make_unique<fs::Area>();
    const fs::QueueShape banks{.service = 2'500, .take = true, .bank_mask = 7, .bank_hold = 21, .bank_leave = 24};
    CHECK(fs::page_ready(ops, *area, banks, 0, 3, 1'000, 0) == 21'000);
    CHECK(fs::page_ready(ops, *area, banks, 0, 11, 1'000, 0) == 1'000 + 40'000 + 6);
    CHECK(fs::page_ready(ops, *area, banks, 0, 4, 1'000, 0) == 21'000);
    // The second page takes no slot from the pages that do not wait: the third
    // is 86 ns, not 171 ns, behind the first.
    area = std::make_unique<fs::Area>();
    auto slow = banks;
    slow.turn = 683;
    CHECK(fs::page_ready(ops, *area, slow, 0, 3, 1'000, 0) == 21'086);
    CHECK(fs::page_ready(ops, *area, slow, 0, 11, 1'000, 0) == 1'086 + 40'000 + 6);
    CHECK(fs::page_ready(ops, *area, slow, 0, 4, 1'000, 0) == 21'171);
    // Pending pages may be passed, but the burst still has to move every page.
    // A slow bank lifts the peak only until its deadline is overtaken.
    for (unsigned waits : {1U, 3U}) {
        for (unsigned gap : {0U, 2U}) {
            area = std::make_unique<fs::Area>();
            auto q = slow;
            q.bank_mask = 1023;
            std::uint64_t peak = 0;
            for (unsigned i = 0; i < 990; ++i) {
                const auto page = i <= waits ? 1024 * i : i - waits;
                const auto ready = fs::page_ready(ops, *area, q, 0, page, 1'000 + i * gap, 0);
                if (i == waits + 1) CHECK(ready == 21'171);
                peak = std::max(peak, ready);
                CHECK(peak >= 21'000 + ((i + 1) * 683 + 7) / 8);
                CHECK(area->all_queue[0][0] == 8'000 + (i + 1) * 683);
            }
            CHECK(peak == 21'000 + (990 * 683 + 7) / 8);
            CHECK(fs::page_ready(ops, *area, q, 0, 56, 201'000, 0) == 221'086);
        }
    }
    // A fresh burst arrives just before an earlier read frees its bank.
    area = std::make_unique<fs::Area>();
    slow.bank_mask = 511;
    CHECK(fs::page_ready(ops, *area, slow, 0, 0, 1'000, 0) == 21'086);
    std::uint64_t tail = 0;
    for (auto page : {512U, 1U, 2U})
        tail = std::max(tail, fs::page_ready(ops, *area, slow, 0, page, 20'990, 0));
    CHECK(tail >= 41'247);
    // The visible deadline belongs to the queue word, not the entire device.
    auto split = slow;
    split.word_mask = 1;
    split.word_shift = 1;
    area = std::make_unique<fs::Area>();
    for (unsigned i = 0; i < 5; ++i) fs::page_ready(ops, *area, split, 0, i * 512, 1'000, 1);
    for (unsigned i = 0; i < 380; ++i) {
        const auto ready = fs::page_ready(ops, *area, split, 0, i == 0 ? 513 : i, 1'000, 0);
        if (i == 379) CHECK(ready == 21'000 + (380 * 683 + 7) / 8);
    }
    // An unbalanced stack must move all its pages, including the busy bank's.
    area = std::make_unique<fs::Area>();
    auto striped = slow;
    striped.turn = 80;
    striped.stack_turn = 683;
    for (unsigned i = 0; i < 380; ++i) {
        const auto ready = fs::page_ready(ops, *area, striped, 1, i == 0 ? 513 : i, 1'000, 0);
        if (i == 379) CHECK(ready == 21'000 + (380 * 683 + 7) / 8);
    }
    CHECK(area->stack_queue[1][0] == 8'000 + 380 * 683);
    // Eight stacks at half the link rate. All 1,000 pages use stack 0,
    // including 128 repeat banks. A fresh projection reuses the same area.
    fs::Descriptor hot{};
    hot.magic = fs::kDescriptorMagic;
    hot.stacks = 8;
    hot.sense_ns = 20'000;
    hot.stack_transfer_ps = 42'667;
    hot.page_service_ns = 20'043;
    hot.interleaved = 1;
    hot.directory = 1;
    const auto shape = fs::queue_shape(fs::wait_view(hot, {.banks = true}));
    CHECK(shape.bank_mask == 8191);
    for (unsigned projection = 0; projection < 2; ++projection) {
        for (unsigned j = 0; j < fs::kWaitChannels; ++j)
            area->wait_queue[j][0] = area->stack_queue[j][0] = area->all_queue[j][0] = area->all_queue[j][1] = 0;
        std::fill_n(area->bank_tail, shape.bank_mask + 1, 0);
        std::uint64_t end = 0;
        for (unsigned i = 0; i < 1000; ++i) {
            const auto page = i < 128 ? i * 8 : i < 256 ? 8192 + (i - 128) * 8 : (i - 128) * 8;
            end = std::max(end, fs::page_ready(ops, *area, shape, 0, page, 1'000, i));
        }
        CHECK(end == 63'688);  // 21,000 ns plus 250 turns of 1,366 eighths of a ns.
    }
    // More pages than banks, on a pool of a quarter of the bandwidth that the
    // banks can read: the pool's transfers decide, not the banks.
    {
        fs::Descriptor d{};
        d.magic = fs::kDescriptorMagic;
        d.stacks = 1;
        d.sense_ns = 20'000;
        for (const std::uint64_t transfer_ps : {2'667ULL, 5'333ULL, 10'667ULL, 21'333ULL}) {
            d.stack_transfer_ps = transfer_ps;
            d.page_service_ns = 20'000 + transfer_ps / 1000;
            const auto shape = fs::queue_shape(fs::wait_view(d, {.banks = true}));
            CHECK(shape.bank_mask == 8'191);
            area = std::make_unique<fs::Area>();
            std::uint64_t end = 0;
            for (std::uint32_t i = 0; i < 65'536; ++i) end = std::max(end, fs::page_ready(ops, *area, shape, 0, i, 1'000, i));
            const double least = 65'536.0 * static_cast<double>(transfer_ps) / 1e3;
            const auto took = static_cast<double>(end - 1'000);
            CHECK(took >= 0.99 * least && took <= 1.05 * (least + 20'000));
        }
    }
    // A run without waits takes no turn.
    area = std::make_unique<fs::Area>();
    link.take = false;
    CHECK(fs::pool_turn(ops, *area, link, 0, 1'000, 0, 1) == 1'086);
    CHECK(fs::pool_turn(ops, *area, link, 0, 1'000, 0, 1) == 1'086);
}

}  // namespace

#if defined(HBFSIM_TEST_DEVICE_HELPER_PTX)
// Two independent loads, a before b. With fast_wait_each_load a use waits for
// its own load only; what the other one still has to wait is kept in its site's
// page register. Before a label or branch every pending load is settled.
void check_each_load()
{
    const std::string head = R"(.version 9.0
.target sm_120
.address_size 64

.visible .entry pair_kernel(
	.param .u64 pair_kernel_param_0,
	.param .u64 pair_kernel_param_1
)
{
	.reg .b32 	%r<40>;
	.reg .b64 	%rd<20>;

	ld.param.u64 	%rd1, [pair_kernel_param_0];
	ld.param.u64 	%rd2, [pair_kernel_param_1];
	ld.global.u32 	%r1, [%rd1];
	ld.global.u32 	%r2, [%rd2];
)";
    const std::string tail = "\tst.global.u32 \t[%rd2+4], %r5;\n\tret;\n}\n";
    const std::string use_a = "\tadd.s32 \t%r3, %r1, 7;\n", use_b = "\tadd.s32 \t%r4, %r2, 9;\n",
                      both = "\tadd.s32 \t%r5, %r3, %r4;\n", use = "// HBFSim FAST wait: use ";
    for (const bool reverse : {false, true}) {
        const auto &first = reverse ? use_b : use_a, &second = reverse ? use_a : use_b;
        auto request = request_for(head + first + second + both + tail);
        const auto together = hbfsim::ptx::transform_ptx(request);
        CHECK(count(together.output_ptx, use) == 1);
        CHECK(together.load_waits.uses == 1 && together.load_waits.early == 1 && together.load_waits.boundaries == 0);
        request.fast_wait_each_load = true;
        const auto each = hbfsim::ptx::transform_ptx(request);
        CHECK(each.wait_mode == "wait");
        const auto body = entry_of(each.output_ptx, "pair_kernel");
        CHECK(count(body, use) == 2);
        const auto one = body.find(use), two = body.find(use, one + 1);
        CHECK(one < body.find(first) && body.find(first) < two && two < body.find(second));
        // One claim and one turn in the queue for both pages.
        CHECK(count(body, "atom.relaxed.gpu.global.add.u64 %hwx_y") == count(entry_of(together.output_ptx, "pair_kernel"),
                                                                              "atom.relaxed.gpu.global.add.u64 %hwx_y"));
        // No further register outlives a wait: %hwx_ and %hgl_ names are scratch of one block.
        const auto declared = [](const std::string& text) {
            return count(text, ".reg .b32 %hwl_") + count(text, ".reg .b64 %hwl_") +
                   count(text, ".reg .b32 %hbfsim_") + count(text, ".reg .b64 %hbfsim_");
        };
        CHECK(declared(body) == declared(entry_of(together.output_ptx, "pair_kernel")));
        for (const std::string edge : {"$join:\n", "\tbra $join;\n$join:\n"}) {
            auto split = request;
            split.full_ptx = head + edge + first + second + both + tail;
            split.fast_wait_each_load = false;
            const auto out = hbfsim::ptx::transform_ptx(split);
            const auto text = entry_of(out.output_ptx, "pair_kernel");
            CHECK(count(text, use) == 1);
            CHECK(text.find(use) < text.find(edge.substr(0, edge.find('\n'))));
            CHECK(out.load_waits.uses == 0 && out.load_waits.boundaries == 1);
            // Carried loads share one deadline: one wait, at the first use of either.
            split.fast_wait_each_load = true;
            const auto carried = entry_of(hbfsim::ptx::transform_ptx(split).output_ptx, "pair_kernel");
            CHECK(count(carried, use) == 1 && carried.find("$join:") < carried.find(use) &&
                  carried.find(use) < carried.find(first));
        }
        // A forward branch does not need the values: their deadline goes with the
        // lanes, over the branch and the label, to the first use on either side.
        {
            auto over = request;
            over.full_ptx = replaced(head, "\t.reg .b64", "\t.reg .pred \t%p<4>;\n\t.reg .b64") +
                            "\tsetp.eq.u64 \t%p1, %rd1, 0;\n\t@%p1 bra \t$skip;\n\tld.global.u32 \t%r9, [%rd1+8192];\n" + first +
                            "\tst.global.u32 \t[%rd2+8], %r9;\n$skip:\n" + second + both + tail;
            const auto body = entry_of(hbfsim::ptx::transform_ptx(over).output_ptx, "pair_kernel");
            const auto branch = body.find("@%p1 bra"), skip = body.find("$skip:");
            CHECK(body.find(use) > branch);
            CHECK(count(body.substr(0, branch), "// HBFSim FAST wait: carry") == 1);
            // Taken: the first two loads are still open at the label. Not taken: the
            // use in between has waited for them.
            CHECK(body.find(use, skip) < body.find(second, skip));
            CHECK(body.find(use, branch) < body.find(first, branch));
#if defined(HBFSIM_TEST_PTXAS)
            const std::string name = std::string("wait_carry") + (reverse ? "r" : "");
            std::ofstream(name + ".ptx") << hbfsim::ptx::transform_ptx(over).output_ptx;
            const auto command = std::string(HBFSIM_TEST_PTXAS) + " -arch=sm_120 " + name + ".ptx -o " + name + ".cubin";
            CHECK(std::system(command.c_str()) == 0);
#endif
            over.fast_wait_each_load = false;
            const auto now = entry_of(hbfsim::ptx::transform_ptx(over).output_ptx, "pair_kernel");
            CHECK(now.find(use) < now.find("@%p1 bra"));
        }
        // Labels in braces are not visible outside: the wait goes before, for what is
        // used inside, or for all loads if the block ends inside.
        for (const bool apart : {false, true}) {
            auto scoped = request;
            scoped.fast_wait_each_load = apart;
            scoped.full_ptx = head + "\t{\n\t.reg .b32 %in;\n\tadd.s32 \t%in, " + (reverse ? "%r2" : "%r1") + ", 1;\n\tmov.b32 \t%r5, %in;\n\t}\n" +
                              first + second + both + tail;
            const auto body = entry_of(hbfsim::ptx::transform_ptx(scoped).output_ptx, "pair_kernel");
            CHECK(body.find(use) < body.find(".reg .b32 %in;") && count(body, use) == (apart ? 2 : 1));
#if defined(HBFSIM_TEST_PTXAS)
            std::ofstream("wait_scope.ptx") << hbfsim::ptx::transform_ptx(scoped).output_ptx;
            CHECK(std::system((std::string(HBFSIM_TEST_PTXAS) + " -arch=sm_120 wait_scope.ptx -o wait_scope.cubin").c_str()) == 0);
#endif
        }
        {
            auto call = request;
            call.full_ptx = replaced(head, ".visible .entry", ".func sink(.param .b32 sink_param_0)\n{\n\tret;\n}\n.visible .entry") +
                            "$join:\n\t{ // callseq 0, 0\n\t.param .b32 param0;\n\tst.param.b32 \t[param0], " + (reverse ? "%r2" : "%r1") +
                            ";\n\tcall sink, (param0);\n\t} // callseq 0\n" + first + second + both + tail;
            const auto body = entry_of(hbfsim::ptx::transform_ptx(call).output_ptx, "pair_kernel");
            CHECK(count(body, use) == 1 && body.find("$join:") < body.find(use) && body.find(use) < body.find("callseq"));
        }
        // Writing over the other register waits for that load, too.
        auto over = request;
        over.full_ptx = head + first + "\tmov.b32 \t" + (reverse ? "%r1" : "%r2") + ", 5;\n" + second + both + tail;
        const auto text = entry_of(hbfsim::ptx::transform_ptx(over).output_ptx, "pair_kernel");
        const auto again = text.find(use, text.find(use) + 1);
        CHECK(count(text, use) == 2 && again < text.find(", 5;"));
#if defined(HBFSIM_TEST_PTXAS)
        for (int kind = 0; kind < 6; ++kind) {
            auto pool = request;
            pool.fast_block_frequency = kind == 1;
            pool.fast_banks = kind == 2 || kind == 4;
            pool.fast_cache = kind == 3 || kind == 4;
            pool.fast_uncached = kind == 5;
            const auto name = "wait_each_" + std::to_string(kind) + (reverse ? "r" : "");
            const auto made = hbfsim::ptx::transform_ptx(pool);
            CHECK(made.wait_mode == "wait" && count(entry_of(made.output_ptx, "pair_kernel"), use) == 2);
            std::ofstream(name + ".ptx") << made.output_ptx;
            const auto command = std::string(HBFSIM_TEST_PTXAS) + " -arch=sm_120 " + name + ".ptx -o " + name + ".cubin";
            CHECK(std::system(command.c_str()) == 0);
        }
#endif
    }
    // The two rules write the same code where they do the same: every use names all
    // pending loads and no forward branch finds one. The label here has a load behind it only.
    {
        const std::string quiet = replaced(replaced(head, "pair_kernel", "quiet_kernel"), "\t.reg .b64", "\t.reg .pred \t%p<4>;\n\t.reg .b64") + both +
                                  "\tadd.s32 \t%r5, %r1, %r2;\n\tsetp.eq.s32 \t%p1, %r5, 0;\n\t@%p1 bra \t$skip;\n" +
                                  "\tst.global.u32 \t[%rd2+8], %r5;\n$skip:\n" + tail;
        auto alone = request_for(quiet);
        alone.fast_uncached = true;
        for (int i = 0; i < 2; ++i, alone.fast_uncached = false) {
            alone.fast_wait_each_load = false;
            const auto together = hbfsim::ptx::transform_ptx(alone);
            CHECK(together.load_waits.uses == 1 && together.load_waits.early == 0 && together.load_waits.boundaries == 0);
            alone.fast_wait_each_load = true;
            CHECK(hbfsim::ptx::transform_ptx(alone).output_ptx == together.output_ptx);
        }
        // Decided for each kernel of a module.
        const auto body = head + use_a + use_b + both + tail;
        auto two = request_for(body + quiet.substr(quiet.find(".visible .entry")));
        two.fast_wait_each_load = true;
        const auto made = hbfsim::ptx::transform_ptx(two).output_ptx;
        CHECK(count(entry_of(made, "pair_kernel"), use) == 2 && count(entry_of(made, "quiet_kernel"), use) == 1);
        CHECK(count(entry_of(made, "quiet_kernel"), "%hbfsim_w_k") == 0);
    }
    // The first use inside a loop, and a run of loads that moves together:
    // its registers wait for both pages the run can touch.
    std::string loop = head + "$again:\n";
    for (int i = 0; i < 4; ++i)
        loop += "\tld.global.u32 \t%r" + std::to_string(10 + i) + ", [%rd1+" + std::to_string(256 * i) + "];\n";
    loop += "\tld.global.u32 \t%r20, [%rd2];\n\tadd.s32 \t%r21, %r11, 1;\n\tadd.s32 \t%r22, %r20, %r21;\n"
            "\tadd.s64 \t%rd1, %rd1, 1024;\n\tsetp.lt.s32 \t%p1, %r22, 100;\n\t@%p1 bra \t$again;\n" + tail;
    loop = replaced(loop, "\t.reg .b64", "\t.reg .pred \t%p<4>;\n\t.reg .b64");
    auto request = request_for(loop);
    auto shared = hbfsim::ptx::transform_ptx(request).load_waits;
    CHECK(shared.uses_in_loop == 1 && shared.early_in_loop == 1 && shared.boundaries == 1);
    request.fast_wait_each_load = true;
    shared = hbfsim::ptx::transform_ptx(request).load_waits;
    // The one boundary is the loop's label, with the loads in front of it.
    CHECK(shared.uses_in_loop == 2 && shared.boundaries == 1);
}

// Two rows of one matrix per pass, as in a recovered tensor-core kernel. One
// last-page register for both would make every load claim its page on every pass.
const std::string kTileUse =
    "\tmma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%f1, %f2, %f3, %f4}, "
    "{%r1, %r2, %r3, %r4}, {%r5, %r6}, {%f1, %f2, %f3, %f4};\n";
const std::string kTile = R"(.version 9.0
.target sm_120
.address_size 64

.visible .entry tile_kernel(
	.param .u64 tile_kernel_param_0,
	.param .u64 tile_kernel_param_1
)
{
	.reg .b32 	%r<40>;
	.reg .f32 	%f<8>;
	.reg .pred 	%p<4>;
	.reg .b64 	%rd<20>;

L_0000:
	ld.param.u64 	%rd1, [tile_kernel_param_0];
L_0010:
	ld.param.u64 	%rd2, [tile_kernel_param_1];
L_0020:
	mov.b32 	%r30, 0;
L_0030:
	ld.global.v4.u32 	{%r1, %r2, %r3, %r4}, [%rd1];
L_0040:
	ld.global.v4.u32 	{%r5, %r6, %r7, %r8}, [%rd2];
L_0050:
	add.s64 	%rd1, %rd1, 16;
L_0060:
	add.s64 	%rd2, %rd2, 16;
L_0070:
)" + kTileUse + R"(L_0080:
	add.s32 	%r30, %r30, 1;
L_0090:
	setp.lt.s32 	%p1, %r30, 100;
L_00a0:
	@%p1 bra 	L_0030;
L_00b0:
	st.global.f32 	[%rd2], %f1;
L_00c0:
	ret;
}
)";

void check_matrix_rows()
{
    for (const bool each : {false, true}) {
        auto request = request_for(kTile);
        request.fast_wait_each_load = each;
        const auto body = entry_of(hbfsim::ptx::transform_ptx(request).output_ptx, "tile_kernel");
        for (const std::string row : {"%hbfsim_w_r0", "%hbfsim_w_r1"}) {
            CHECK(count(body, ", " + row + ", %hwx_c;") == 1);
            CHECK(count(body, "mov.u32 " + row + ", ") == 1);
        }
        CHECK(count(body, "%hbfsim_w_l") == 0);
        // The rows of a group are a fixed number of pages apart. Were the group's turn on the
        // word of its first page, all groups would share a few words of the queue.
        CHECK(count(body, "add.u32 %hbfsim_w_c, %hbfsim_w_c, 5;") == 1);
        CHECK(count(body, "and.b32 %hwx_u, %hbfsim_w_c, %hwx_u;") >= 1);
#if defined(HBFSIM_TEST_PTXAS)
        std::ofstream("wait_tile.ptx") << hbfsim::ptx::transform_ptx(request).output_ptx;
        CHECK(std::system((std::string(HBFSIM_TEST_PTXAS) + " -arch=sm_120 wait_tile.ptx -o wait_tile.cubin").c_str()) == 0);
#endif
        // Any other loop keeps its one register.
        request.full_ptx = replaced(kTile, kTileUse, "\tadd.s32 \t%r9, %r1, %r5;\n");
        const auto other = entry_of(hbfsim::ptx::transform_ptx(request).output_ptx, "tile_kernel");
        CHECK(count(other, "%hbfsim_w_r") == 0 && count(other, "%hbfsim_w_c") == 0 && count(other, ", %hbfsim_w_l, %hwx_c;") == 2);
    }
}

// The lifter puts the address of the SASS row before every instruction as a label. One
// that no branch names is no place where paths meet: the loads around it stay in flight
// together, as in the native kernel, and wait at their first use.
void check_row_labels()
{
    const std::string use = "// HBFSim FAST wait: use ";
    for (const bool each : {false, true}) {
        auto request = request_for(kTile);
        request.fast_wait_each_load = each;
        const auto body = entry_of(hbfsim::ptx::transform_ptx(request).output_ptx, "tile_kernel");
        CHECK(count(body, use) == 1);
        CHECK(body.find("%r7, %r8}, [%rd2];") < body.find(use) && body.find(use) < body.find("mma.sync"));
        CHECK(count(body, "\nL_0030:\n") == 1 && count(body, "\nL_0040:\n") == 0);
        // A row that a branch names keeps its label, and so does any other label.
        request.fast_wait_each_load = false;
        for (const std::string& text : {replaced(kTile, "L_0020:\n", "L_0020:\n\tsetp.eq.u64 \t%p2, %rd1, 0;\n\t@%p2 bra \tL_0040;\n"),
                                        replaced(kTile, "L_0040:", "$L_0040:"), replaced(kTile, "L_0040:", "L_again:")}) {
            request.full_ptx = text;
            CHECK(count(entry_of(hbfsim::ptx::transform_ptx(request).output_ptx, "tile_kernel"), use) == 2);
        }
        // The lifter writes some rows as a block with registers of its own. Without the row's
        // label the wait for what the block uses still goes before the brace: the label that
        // the code at the kernel's end jumps back to is not visible inside.
        request.fast_wait_each_load = each;
        request.full_ptx = replaced(kTile, "L_0050:\n", "L_0050:\n\t{ .reg .b32 packed_one;\n\tmov.b32 packed_one, 0x3f803f80;\n"
                                                        "\tfma.rn.bf16x2 \t%r9, %r2, packed_one, %r6;\n\t}\n");
        const auto output = hbfsim::ptx::transform_ptx(request).output_ptx;
        const auto scoped = entry_of(output, "tile_kernel");
        CHECK(scoped.find(use) < scoped.find("{ .reg .b32 packed_one;"));
#if defined(HBFSIM_TEST_PTXAS)
        std::ofstream("wait_row_scope.ptx") << output;
        CHECK(std::system((std::string(HBFSIM_TEST_PTXAS) + " -arch=sm_120 wait_row_scope.ptx -o wait_row_scope.cubin").c_str()) == 0);
#endif
    }
}
#endif

int main()
{
    check_view();
    check_partial();
    check_queues();
    const auto plans = hbfsim::ptx::wait::plan_module(kPipeline);
    CHECK(plans.at("pipe_kernel").depth == 2);   // wait_group 1 and 0
    CHECK(plans.at("pipe_kernel").copies == 2);
    CHECK(!plans.at("pipe_kernel").loop_loads);
    CHECK(plans.at("pipe_kernel").refusal.empty());
#if !defined(HBFSIM_TEST_DEVICE_HELPER_PTX)
    std::puts("ptx_wait_transform: no device helper in this build; emission not checked");
    return 0;
#else
    check_each_load();
    check_matrix_rows();
    check_row_labels();
    {
        // The claims of a copy group hold the warp back: their time moves the group's
        // deadline if asked for. Pools that go page by page do it anyway.
        const std::string moved = "add.u32 %hwx_u, %hwx_nd, %hwx_ex;", spent = "// bookkeeping of the group";
        auto request = request_for(kPipeline);
        CHECK(count(entry_of(hbfsim::ptx::transform_ptx(request).output_ptx, "pipe_kernel"), moved) == 1);  // the load
        request.fast_wait_exposed_copies = true;
        const auto exposed = entry_of(hbfsim::ptx::transform_ptx(request).output_ptx, "pipe_kernel");
        CHECK(count(exposed, moved) == 3 && count(exposed, spent) == 2);
        request.fast_cache = true;
        const auto cached = hbfsim::ptx::transform_ptx(request).output_ptx;
        request.fast_wait_exposed_copies = false;
        CHECK(cached == hbfsim::ptx::transform_ptx(request).output_ptx);
#if defined(HBFSIM_TEST_PTXAS)
        std::ofstream("wait_exposed.ptx") << hbfsim::ptx::transform_ptx([] { auto r = request_for(kPipeline); r.fast_wait_exposed_copies = true; return r; }()).output_ptx;
        CHECK(std::system((std::string(HBFSIM_TEST_PTXAS) + " -arch=sm_120 wait_exposed.ptx -o wait_exposed.cubin").c_str()) == 0);
#endif
    }
    const auto result = hbfsim::ptx::transform_ptx(request_for(kPipeline));
    CHECK(result.modified && result.wait_mode == "wait" && result.consume_refusal.empty());
    CHECK(result.coverage.rewritten_instructions == 4);
    const auto entry = entry_of(result.output_ptx, "pipe_kernel");
    CHECK(count(entry, "call") == 0);
    CHECK(count(entry, "// HBFSim FAST wait: copy") == 3);
    CHECK(count(entry, "// HBFSim FAST wait: commit") == 2);
    CHECK(count(entry, "// HBFSim FAST wait: load") == 1);
    // The group takes its turn in the queue with its first copy, not later.
    const auto turn = entry.find("mov.b64 %hbfsim_w_b, %hwx_y;");
    CHECK(count(entry, "mov.b64 %hbfsim_w_b, %hwx_y;") == 1);  // not in the loop
    CHECK(turn < entry.find("cp.async.cg"));
    // A page state of a newer launch is replaced only by the first warp to see it.
    CHECK(count(entry, ".exch.b64 %hwx_v0") == 0 && count(entry, ".cas.b64 %hwx_v0, [%hwx_x], %hwx_v0, %hwx_y;") > 0);
    // One page register per copy of the largest group, one deadline per group.
    CHECK(count(entry, "%hbfsim_w_p<2>") == 1 && count(entry, "%hbfsim_w_q<2>") == 1);
    // A copy site after the group's first reads no memory of its own.
    const auto site = entry.substr(entry.find("// HBFSim FAST wait: copy", entry.find("cp.async.cg")));
    CHECK(count(site.substr(0, site.find("cp.async.cg")), ".global") == 0);
    // Claims, one per copy of the group, follow the commit; the wait precedes
    // the kernel's own.
    const auto commit = entry.find("cp.async.commit_group;");
    const auto first_claim = entry.find("atom.relaxed.gpu.global.max.u64 %hwx_v0");
    CHECK(commit != std::string::npos && first_claim != std::string::npos);
    CHECK(count(entry, "global.max.u64 %hwx_v0") == 2 && count(entry, "global.max.u64 %hwx_v1") == 1);
    const auto use_group = entry.find("// HBFSim FAST wait: use");
    CHECK(use_group < entry.find("cp.async.wait_group 	1;"));
    // Claims and waits stand behind the kernel's code, which only tests.
    const auto end = entry.rfind("ret;");
    CHECK(end != std::string::npos && end < first_claim && end < entry.find("nanosleep.u32"));
    // The ordinary load is issued before its page test and settled before use.
    const auto load = entry.find("ld.global.u32 	%r20");
    const auto use = entry.find("add.s32 	%r22, %r20, %r21;");
    CHECK(load < entry.find("// HBFSim FAST wait: load"));
    const auto settled = entry.find("setp.ne.u32 %hwx_c, %hwl_t");
    CHECK(load < settled && settled < use && entry.find("add.s32 	%r21, %r4, 1;") < settled);
    // A run without waits takes no turn and looks for no ready time behind an
    // ordinary load, where a run with waits hides both in its wait. Behind a
    // copy both runs do the same.
    const auto cold_of = [](const std::string& text, const std::string& site) {
        const auto id = text.substr(text.find("$L__hbfsim_wx_", text.find(site)));
        const auto label = id.substr(0, id.find(';'));
        const auto at = text.find(label + ":");
        return text.substr(at, text.find("bra $L__hbfsim_wb_", at) - at);
    };
    const auto queue = "[%hwx_x+" + std::to_string(offsetof(hbfsim::fast_settle::Area, wait_queue)) + "]";
    const auto load_use = cold_of(entry, "setp.ne.u32 %hwx_c, %hwl_t");
    CHECK(load_use.find("@%hwx_zr bra") < load_use.find(queue) && load_use.find(queue) != std::string::npos);
    CHECK(count(load_use, "@%hwx_zr bra") == 4);  // two clocks, the turn, the ready times
    CHECK(count(cold_of(entry, "// HBFSim FAST wait: commit"), "%hwx_zr bra") == 0);
    // The word with the launch's longest chain is read before it is written.
    const auto longest = std::to_string(offsetof(hbfsim::fast_settle::Area, wait_launch)) + "]";
    CHECK(load_use.find("ld.relaxed.gpu.global.u64 %hwx_t0, [%hwx_s+" + longest) <
          load_use.find("atom.relaxed.gpu.global.max.u64 %hwx_y, [%hwx_x+" + longest));
    // The access counters are built only on request.
    CHECK(count(entry, "accounting") == 0);
    auto counting = request_for(kPipeline);
    counting.fast_access_count = true;
    // They are kept by SM: single words, written by every block at its end,
    // took more time than the read latency that a run measures.
    const auto counted = entry_of(hbfsim::ptx::transform_ptx(counting).output_ptx, "pipe_kernel");
    CHECK(count(counted, "__hbfsim_access_accounting_by_sm") > 0);
    CHECK(count(counted, "__hbfsim_access_accounting_counters") == 0);

    // An optional copy, its commit in the next basic block: the claims are
    // made before the block ends and the commit takes their deadline.
    const auto split = replaced(kPipeline, "	cp.async.commit_group;\n	mov.u32 	%r4, 0;",
                                "	mov.u32 	%r4, 0;\n$L__split:\n	cp.async.commit_group;");
    const auto optional = hbfsim::ptx::transform_ptx(request_for(split));
    CHECK(optional.wait_mode == "wait");
    const auto optional_entry = entry_of(optional.output_ptx, "pipe_kernel");
    const auto open_claims = optional_entry.find("// HBFSim FAST wait: open group");
    CHECK(open_claims != std::string::npos && open_claims < optional_entry.find("$L__split:"));
    CHECK(count(optional_entry, "global.max.u64 %hwx_v0") == 2);
    CHECK(count(optional_entry, "mov.b32 %hbfsim_w_o, 0;") >= 2);  // at the entry and by the commit
    CHECK(count(entry, "%hbfsim_w_o") == 0);                      // only where it is needed

    // What the wait does not cover: the computed stall for the default, the
    // consume-point wait for an explicit request, with the reason.
    const auto guarded = replaced(kPipeline, "	cp.async.commit_group;\n	mov.u32 	%r4, 0;",
                                  "	@%p1 cp.async.commit_group;\n	mov.u32 	%r4, 0;");
    auto other = hbfsim::ptx::transform_ptx(request_for(guarded));
    // (The computed stall does not cover this one either: the settle rule.)
    CHECK(other.wait_mode.empty() && other.consume_refusal == "async_copy_completion_without_wait_group");
    auto many = request_for(kPipeline);
    many.fast_refetch = true;
    CHECK(hbfsim::ptx::transform_ptx(many).consume_refusal == "wait_refetch");
    auto explicit_wait = many;
    explicit_wait.fast_wait_or_slack = false;
    CHECK(hbfsim::ptx::transform_ptx(explicit_wait).wait_mode == "consume");
    auto random = request_for(kPipeline);
    random.fast_cache = random.fast_random_cache = true;
    CHECK(hbfsim::ptx::transform_ptx(random).consume_refusal == "wait_random_cache");
    auto sized = request_for(kPipeline);
    sized.request_bytes = true;
    CHECK(hbfsim::ptx::transform_ptx(sized).consume_refusal == "wait_request_bytes");
    // Every kind of pool waits in the kernel, without a call.
    using Request = hbfsim::ptx::TransformRequest;
    std::map<std::string, std::string> kinds;
    for (const auto& [name, set] : {std::pair<const char*, void (*)(Request&)>{"stacks", [](Request& r) { r.fast_interleaved = true; }},
                                    {"cache", [](Request& r) { r.fast_cache = true; }},
                                    {"cached_stacks", [](Request& r) { r.fast_cache = r.fast_interleaved = true; }},
                                    {"flash", [](Request& r) { r.fast_flash = true; }},
                                    {"banks", [](Request& r) { r.fast_banks = true; }},
                                    {"cached_banks", [](Request& r) { r.fast_cache = r.fast_banks = true; }},
                                    {"striped_banks", [](Request& r) { r.fast_interleaved = r.fast_banks = true; }},
                                    {"native", [](Request& r) { r.fast_interleaved = r.fast_banks = r.fast_native = true; }},
                                    {"shared", [](Request& r) { r.fast_cache = r.fast_shared_link = true; }},
                                    {"reads", [](Request& r) { r.fast_uncached = r.request_bytes = true; }}}) {
        auto pool = request_for(kPipeline);
        set(pool);
        const auto out = hbfsim::ptx::transform_ptx(pool);
        CHECK(out.wait_mode == "wait" && out.consume_refusal.empty());
        const auto text = entry_of(out.output_ptx, "pipe_kernel");
        CHECK(count(text, "call") == 0);
        const bool directory = pool.fast_cache || pool.fast_interleaved;
        // One snapshot per reservation, shared by all sites in a commit group.
        const auto snapshots = count(text, "ld.acquire.gpu.global.u64 %hwx_cover_ns");
        CHECK((snapshots != 0) == pool.fast_banks);
        if (pool.fast_banks) {
            CHECK(count(text, "redux.sync.max.u32 %hwx_qword") == snapshots);
            CHECK(count(text, "redux.sync.max.u32 %hwx_cover,") == snapshots);
            CHECK(count(text, "red.release.gpu.global.max.u64 [%hwx_covered_ptr]") > snapshots);
            CHECK(count(text, "setp.gt.and.s32 %hwx_p, %hwx_tk, 0, %hwx_p;") >= snapshots);
            // A stack's turn is final. Only a copy whose part of an HBM page had one gives its own back, once per site.
            const auto returned = count(text, "red.relaxed.gpu.global.add.u64 [%hwx_x+" +
                                                  std::to_string(offsetof(hbfsim::fast_settle::Area, stack_queue)) + "]");
            CHECK(returned == (pool.fast_native ? count(text, "atom.relaxed.gpu.global.or.b64 %hwx_co") : 0) &&
                  (returned > 0) == pool.fast_native);
        }
        CHECK((count(text, "ld.relaxed.gpu.global.u64 %hwx_wd0") > 0) == directory);
        CHECK((count(text, ", %hwx_ck0, %hwx_nx0;") > 0) == pool.fast_cache);
        // Without waits it still fills the HBM cache.
        const auto cold = cold_of(text, "setp.ne.u32 %hwx_c, %hwl_t");
        CHECK(count(cold, "@%hwx_zr bra") > 0);
        if (pool.fast_cache) CHECK(cold.rfind("@%hwx_zr bra $L__hbfsim_wzp") < cold.rfind(", %hwx_ck0, %hwx_nx0;"));
        // Only a shared link asks a host, once per launch. A kernel built for
        // a cached pool has the claims of every placement, this one included.
        CHECK(count(text, "st.release.sys.global.u64") == (pool.fast_shared_link || pool.fast_cache ? 1 : 0));
        if (pool.fast_shared_link || pool.fast_cache) {
            const auto deadline = text.find("add.u64 %hwx_deadline, %hwx_n, 5000000000;");
            CHECK(deadline < text.find("st.release.sys.global.u64"));
            CHECK(text.find("sub.s64 %hwx_y, %hwx_y, %hwx_deadline;") != std::string::npos);
            CHECK(text.find("setp.gt.s64 %hwx_p, %hwx_y, 0;") != std::string::npos);
            // The signed difference is positive only after the deadline, even across timer wrap.
            for (std::uint64_t start : {0ULL, ~0ULL - 5'000'000'000ULL, ~0ULL - 8ULL}) {
                const auto expired = [start](std::uint64_t elapsed) {
                    return static_cast<std::int64_t>((start + elapsed) - (start + 5'000'000'000ULL)) > 0;
                };
                CHECK(!expired(0) && !expired(4'999'999'999ULL) && !expired(5'000'000'000ULL));
                CHECK(expired(5'000'000'001ULL) && expired(10'000'000'000ULL));
            }
            CHECK(text.find("sub.s64 %hwx_y, %hwx_y, %hwx_n;") == std::string::npos);
        }
        CHECK((count(text, "[%hwx_x+" + std::to_string(offsetof(hbfsim::fast_settle::Area, stack_queue)) + "]") > 0) == directory);
        // A run without a page directory numbers the pages itself.
        CHECK((count(text, "shl.b64 %hwx_wd0, %hwx_wd0, 16;") > 0) == directory);
        kinds[name] = out.output_ptx;
    }
    // Pages in HBM take a turn on their stack only: no bank, no slot of the HBF pool.
    CHECK(count(kinds["striped_banks"], "%hwx_nt") == 0);
    CHECK(count(kinds["native"], "%hwx_nt0") > 0);
    CHECK(count(kinds["native"], "atom.relaxed.gpu.global.add.u64 %hwx_bq0") ==
          count(kinds["striped_banks"], "atom.relaxed.gpu.global.add.u64 %hwx_bq0"));
    // Copies charge what they read of such a page, not the page: they note the part, and a new one takes a turn.
    CHECK(count(kinds["striped_banks"], "%hwx_pt") == 0 && count(kinds["native"], "mov.u32 %hbfsim_w_d0, %hwx_pt;") > 0);
    CHECK(count(kinds["native"], "atom.relaxed.gpu.global.or.b64 %hwx_co0") > 0);
    // A chain of dependent loads waits in the kernel, like any other.
    const std::string chain = R"(.version 9.0
.target sm_120
.address_size 64
.visible .entry chain(.param .u64 chain_param_0)
{
	.reg .pred %p<2>;
	.reg .b32 %r<9>;
	.reg .b64 %rd<9>;
	ld.param.u64 %rd1, [chain_param_0];
	mov.b32 %r1, 0;
$L__BB0_1:
	ld.global.u64 %rd1, [%rd1];
	add.s32 %r1, %r1, 1;
	setp.ne.s32 %p1, %r1, 128;
	@%p1 bra $L__BB0_1;
	ret;
}
)";
    auto serial = request_for(chain);
    CHECK(hbfsim::ptx::transform_ptx(serial).wait_mode == "wait");
    serial.fast_auto_serial = true;
    other = hbfsim::ptx::transform_ptx(serial);
    CHECK(other.wait_mode == "wait" && !other.auto_serial);
    // An unrolled loop over an array: behind a new page the warp reads ahead what
    // this pass and the next one read. Not for loads at other places.
    std::string loop = chain;
    loop.replace(loop.find("	ld.global.u64 %rd1, [%rd1];\n"), 29,
                 "	ld.global.u32 %r2, [%rd1+-128];\n	add.s32 %r1, %r1, %r2;\n"
                 "	ld.global.u32 %r3, [%rd1];\n	add.s32 %r1, %r1, %r3;\n"
                 "	ld.global.u32 %r4, [%rd1+128];\n	add.s32 %r1, %r1, %r4;\n"
                 "	ld.global.u32 %r5, [%rd1+256];\n	add.s32 %r1, %r1, %r5;\n	add.s64 %rd1, %rd1, 512;\n");
    CHECK(loop.find("[%rd1];") != std::string::npos);
    const auto ahead = hbfsim::ptx::transform_ptx(request_for(loop)).output_ptx;
    CHECK(count(ahead, "prefetch.global.L2 [%hwx_y];") == 2 && count(ahead, "setp.lt.u32 %hwx_h, %hwx_u, 8;") == 2);
    CHECK(count(cold_of(ahead, "// HBFSim FAST wait: load"), "prefetch.global.L2") == 1);
    // Its loads go together, the first and the last are tested, and one wait
    // stands before the first use.
    CHECK(count(ahead, "// HBFSim FAST wait: load") == 2 && count(ahead, "// HBFSim FAST wait: use") == 1);
    CHECK(ahead.find("ld.global.u32 %r5,") < ahead.find("// HBFSim FAST wait: use") &&
          ahead.find("// HBFSim FAST wait: use") < ahead.find("add.s32 %r1, %r1, %r2;"));
    const auto gathered = hbfsim::ptx::wait::gather_loads(loop);
    CHECK(hbfsim::ptx::wait::gather_loads(gathered) == gathered && gathered.size() == loop.size());
    // A write, a changed address or an earlier use of a target keep a load in
    // its place.
    for (const auto* line : {"	st.global.u32 [%rd3], %r1;\n", "	add.s64 %rd1, %rd1, 0;\n", "	mov.b32 %r1, %r5;\n",
                             "	membar.gl;\n", "$L__BB0_2:\n"}) {
        auto held = loop;
        held.insert(held.find("	ld.global.u32 %r5,"), line);
        CHECK(hbfsim::ptx::wait::gather_loads(held) == held);
    }
    auto two = loop;  // another array between them: both gather
    for (const auto* target : {"%r2", "%r3", "%r4", "%r5"}) {
        const auto at = two.find("	add.s32 %r1, %r1, " + std::string(target));
        two.insert(at, "	ld.global.f32 %f" + std::string(target + 2) + ", [%rd2+" + std::to_string(4 * (target[2] - '2')) + "];\n");
    }
    const auto both = hbfsim::ptx::wait::gather_loads(two);
    CHECK(both.find("[%rd1+256]") < both.find("[%rd2+0]") && both.find("[%rd2+12]") < both.find("add.s32 %r1, %r1, %r2;"));
    auto apart = loop;
    apart.replace(apart.find("+256"), 4, "+640");
    CHECK(count(hbfsim::ptx::transform_ptx(request_for(apart)).output_ptx, "prefetch.global") == 0);
    auto backed_loop = request_for(loop);
    backed_loop.fast_capacity = true;
    CHECK(count(hbfsim::ptx::transform_ptx(backed_loop).output_ptx, "prefetch.global") == 0);
    // A compiler that knows .pragma "frequency": every labelled block behind the
    // kernel's own code is marked as one that hardly runs, none in front of it.
    auto rare = request_for(kPipeline);
    rare.fast_cache = rare.fast_banks = rare.fast_block_frequency = true;
    const auto marked = hbfsim::ptx::transform_ptx(rare).output_ptx;
    {
        CHECK(marked.find(".version 9.0") != std::string::npos);
        const auto text = entry_of(marked, "pipe_kernel");
        const auto behind = text.find("\n$L__hbfsim_wx_");
        CHECK(behind != std::string::npos);
        // The visit itself runs whenever a lane comes to another page: only what
        // follows for new pages, and the wait, are marked.
        CHECK(count(text.substr(behind), ".pragma \"frequency 1\";") > 4);
        CHECK(text.find("atom.relaxed.gpu.global.max.u64", behind) < text.find(".pragma \"frequency 1\";", behind));
        // Its own blocks by loop depth, so that ptxas does not take them for rare.
        const auto own = text.substr(0, behind);
        CHECK(count(own, ".pragma \"frequency 10\";") > 0 && count(own, ".pragma \"frequency 300\";") > 0);
        CHECK(count(own, "$L__BB0_1:\n.pragma \"frequency 300\";") == 1);
        CHECK(count(hbfsim::ptx::transform_ptx(request_for(kPipeline)).output_ptx, "frequency") == 0);
        // PTX of the first toolkit for this device is read as PTX ISA 9.0.
        auto older = rare;
        older.full_ptx = replaced(kPipeline, ".version 9.0", ".version 8.7");
        CHECK(hbfsim::ptx::transform_ptx(older).output_ptx == marked);
    }
    // File-backed ranges: the translated address is loaded, the page is
    // claimed under the program's address.
    auto backed = request_for(kPipeline);
    backed.fast_capacity = true;
    const auto translated = hbfsim::ptx::transform_ptx(backed);
    CHECK(translated.wait_mode == "wait");
#if defined(HBFSIM_TEST_PTXAS)
    for (const auto& [name, text] : {std::pair{"wait_pipe", result.output_ptx},
                                     std::pair{"wait_capacity", translated.output_ptx},
                                     std::pair{"wait_counted", hbfsim::ptx::transform_ptx(counting).output_ptx},
                                     std::pair{"wait_split", optional.output_ptx},
                                     std::pair{"wait_chain", hbfsim::ptx::transform_ptx(request_for(chain)).output_ptx},
                                     std::pair{"wait_loop", ahead}, std::pair{"wait_marked", marked},
                                     std::pair{"wait_stacks", kinds["stacks"]}, std::pair{"wait_cache", kinds["cache"]},
                                     std::pair{"wait_cached_stacks", kinds["cached_stacks"]},
                                     std::pair{"wait_shared", kinds["shared"]},
                                     std::pair{"wait_banks", kinds["banks"]},
                                     std::pair{"wait_cached_banks", kinds["cached_banks"]},
                                     std::pair{"wait_striped_banks", kinds["striped_banks"]},
                                     std::pair{"wait_flash", kinds["flash"]}, std::pair{"wait_reads", kinds["reads"]}}) {
        const std::string file = std::string(name) + ".ptx";
        std::ofstream(file) << text;
        const auto command = std::string(HBFSIM_TEST_PTXAS) + " -arch=sm_120 " + file + " -o " + name + ".cubin";
        CHECK(std::system(command.c_str()) == 0);
    }
#endif
    std::puts("ptx_wait_transform: all checks passed");
    return 0;
#endif
}
