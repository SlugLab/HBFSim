// Claims of the in-kernel wait that go on page by page (wait_emit.hpp,
// Options::by_page): stacks with queues of their own, the HBM cache, flash.
//
// Registers of the claim that the code below uses: %hwx_my<k> this lane was the
// first in the launch to read site k's page, %hwx_cnt their number in the warp,
// %hwx_dr the page directory, %hwx_a the settle area. It leaves each page's
// ready time in its state and in %hwx_lo<k>, and the round trips of all sites
// run side by side. %hwx_htn then depends on the last of them.

#include "flash_emit.hpp"
#include "wait_emit.hpp"
#include "wait_ptx.hpp"

#include <hbfsim/arch_pool.hpp>

#include <algorithm>
#include <bit>
#include <functional>

namespace hbfsim::ptx::wait {
namespace {

using Name = std::function<std::string(std::size_t)>;
Name indexed(const char* prefix)
{
    return [prefix](std::size_t k) { return "%hwx_" + std::string(prefix) + text(k); };
}
const Name mine = indexed("my"), miss = indexed("ms"), ready = indexed("rd"), set = indexed("set"),
           word_end = indexed("en"), clock_word = indexed("ck");

// [%hwx_x] = the page's directory word.
std::string directory_address(const std::string& page)
{
    return "mad.wide.u32 %hwx_x, " + page + ", 8, %hwx_dr;\n";
}

// [%hwx_x + offsetof(TagSet, clock)] = the clock word of set 's'.
std::string set_address(const std::string& s)
{
    return view("u64", "%hwx_y", offsetof(fs::WaitView, cache_sets)) +
           "mad.wide.u32 %hwx_x, " + s + ", " + text(sizeof(arch::TagSet)) + ", %hwx_y;\n";
}

const auto kClock = text(offsetof(arch::TagSet, clock));

// [%hwx_x] = the queue of a page's stack. A stack's words take its pages in
// turn: page / stacks. The warp's word would not do, since a kernel's warps often
// read pages that are a fixed number apart, always of one stack.
std::string stack_address(const std::string& page, const std::string& word)
{
    return "{\n.reg .b32 %hwx_ss, %hwx_sd;\n" + view("u32", "%hwx_ss", offsetof(fs::WaitView, stack_shift)) +
           "cvt.u32.u64 %hwx_u, " + word + ";\n"
           "bfe.u32 %hwx_u, %hwx_u, " + text(arch::kDirectoryStackShift) + ", 4;\n"
           "shl.b32 %hwx_u, %hwx_u, %hwx_ss;\n"
           "sub.u32 %hwx_sd, " + text(std::countr_zero(fs::kWaitChannels)) + ", %hwx_ss;\n"
           "shr.u32 %hwx_sd, " + page + ", %hwx_sd;\n" + view("u32", "%hwx_ss", offsetof(fs::WaitView, stack_mask)) +
           "and.b32 %hwx_sd, %hwx_sd, %hwx_ss;\n"
           "add.u32 %hwx_u, %hwx_u, %hwx_sd;\n"
           "and.b32 %hwx_u, %hwx_u, " + text(fs::kWaitChannels - 1) + ";\n"
           "mad.wide.u32 %hwx_x, %hwx_u, " + text(sizeof(fs::Area::stack_queue[0])) + ", %hwx_a;\n}\n";
}

// target = the logical page in a directory word.
std::string logical_page(const std::string& target, const std::string& word)
{
    return "shr.u64 " + target + ", " + word + ", " + text(arch::kDirectoryPageShift) + ";\n"
           "and.b64 " + target + ", " + target + ", " + text(arch::kDirectoryPageMask) + ";\n";
}

// target = arch::cache_set of the page in 'word'.
std::string cache_set(const std::string& target, const std::string& word)
{
    const auto mixed = [](int shift, std::uint64_t factor) {
        return "shr.u64 %hwx_y, %hwx_x, " + text(shift) + ";\n"
               "xor.b64 %hwx_x, %hwx_x, %hwx_y;\n" +
               (factor == 0 ? std::string{}
                            : "mul.lo.s64 %hwx_x, %hwx_x, " + text(static_cast<std::int64_t>(factor)) + ";\n");
    };
    return logical_page("%hwx_x", word) +
           // the key is the page + 1 (arch::directory_set)
           "add.s64 %hwx_x, %hwx_x, " + text(static_cast<std::int64_t>(0x9e3779b97f4a7c15ULL + 1)) + ";\n" +
           mixed(30, 0xbf58476d1ce4e5b9ULL) + mixed(27, 0x94d049bb133111ebULL) + mixed(31, 0) +
           "shr.u64 %hwx_x, %hwx_x, 32;\n"
           "cvt.u32.u64 %hwx_u, %hwx_x;\n" + view("u32", "%hwx_w", offsetof(fs::WaitView, cache_set_count)) +
           "mul.hi.u32 " + target + ", %hwx_u, %hwx_w;\n";
}

// target = arch::directory_tag of a page.
std::string tag(const std::string& target, const std::string& word, const std::string& page)
{
    return logical_page(target, word) + "add.s64 " + target + ", " + target + ", 1;\n"
           "cvt.u64.u32 %hwx_y, " + page + ";\n"
           "add.s64 %hwx_y, %hwx_y, 1;\n"
           "shl.b64 %hwx_y, %hwx_y, " + text(arch::kDirectoryPageBits) + ";\n"
           "or.b64 " + target + ", " + target + ", %hwx_y;\n";
}

// Adds the number of lanes with 'predicate' to 'sum'.
std::string count_lanes(const std::string& predicate, const std::string& sum)
{
    return "vote.sync.ballot.b32 %hwx_u, " + predicate + ", %hwx_am;\n"
           "popc.b32 %hwx_u, %hwx_u;\n"
           "add.u32 " + sum + ", " + sum + ", %hwx_u;\n";
}

// A page whose fill is in flight, from a prefetch or another launch:
// arch::directory_fill_time. %hwx_in: the lane has such a page.
std::string fill_in_flight(const std::string& page, const std::string& word, const std::string& s,
                           const std::string& target)
{
    const auto entry = [](std::size_t field) { return "[%hwx_x+" + text(field) + "]"; };
    const auto label = "$L__hbfsim_wf_" + target.substr(1) + "_@n@";
    return "vote.sync.any.pred %hwx_p, %hwx_in, %hwx_am;\n"
           "@!%hwx_p bra " + label + ";\n"
           "{\n.reg .b64 %hwx_g, %hwx_t1, %hwx_t2, %hwx_rt;\n" +
           tag("%hwx_g", word, page) +
           "cvt.u32.u64 %hwx_u, " + word + ";\n"
           "bfe.u32 %hwx_u, %hwx_u, " + text(arch::kDirectoryWayShift) + ", 5;\n" +
           view("u32", "%hwx_w", offsetof(fs::WaitView, cache_ways)) +
           "mad.lo.u32 %hwx_u, " + s + ", %hwx_w, %hwx_u;\n" +
           view("u64", "%hwx_y", offsetof(fs::WaitView, cache_entries)) +
           "mad.wide.u32 %hwx_x, %hwx_u, " + text(sizeof(arch::TagEntry)) + ", %hwx_y;\n"
           "mov.b64 %hwx_t1, 0;\nmov.b64 %hwx_t2, 0;\nmov.b64 %hwx_rt, 0;\n"
           "@%hwx_in ld.acquire.gpu.global.u64 %hwx_t1, " + entry(offsetof(arch::TagEntry, tag)) + ";\n"
           "@%hwx_in ld.relaxed.gpu.global.u64 %hwx_rt, " + entry(offsetof(arch::TagEntry, ready_ns)) + ";\n"
           "fence.acq_rel.gpu;\n"
           "@%hwx_in ld.relaxed.gpu.global.u64 %hwx_t2, " + entry(offsetof(arch::TagEntry, tag)) + ";\n"
           "setp.eq.and.u64 %hwx_p, %hwx_t1, %hwx_g, %hwx_in;\n"
           "setp.eq.and.u64 %hwx_p, %hwx_t2, %hwx_g, %hwx_p;\n"
           "mov.u64 %hwx_y, %globaltimer;\n"
           // The installer has not published the tag yet: the page's own service.
           "add.u32 %hwx_u, %hwx_now, %hwx_svc;\n"
           "or.b32 %hwx_u, %hwx_u, " + text(fs::kReadyFlag) + ";\n"
           "{\n.reg .pred %hwx_ok, %hwx_dn;\n"
           "setp.gt.and.u64 %hwx_ok, %hwx_rt, %hwx_y, %hwx_p;\n"
           "setp.le.and.u64 %hwx_dn, %hwx_rt, %hwx_y, %hwx_p;\n"
           "not.pred %hwx_p, %hwx_p;\n"
           "and.pred %hwx_p, %hwx_p, %hwx_in;\n"
           "@%hwx_p mov.u32 " + target + ", %hwx_u;\n"
           "add.s64 %hwx_rt, %hwx_rt, " + text((1U << fs::kReadyUnitShift) - 1) + ";\n"
           "shr.u64 %hwx_rt, %hwx_rt, " + text(fs::kReadyUnitShift) + ";\n"
           "cvt.u32.u64 %hwx_u, %hwx_rt;\n"
           "or.b32 %hwx_u, %hwx_u, " + text(fs::kReadyFlag) + ";\n"
           "@%hwx_ok mov.u32 " + target + ", %hwx_u;\n"
           "or.pred %hwx_p, %hwx_p, %hwx_ok;\n" + count_lanes("%hwx_p", "%hwx_inn") +
           // Complete: later claims need only the word. A word that changed
           // meanwhile stays as it is; its next claim looks again.
           directory_address(page) +
           "or.b64 %hwx_g, " + word + ", " + text(arch::kDirectoryReferenced) + ";\n"
           "or.b64 %hwx_t1, %hwx_g, " + text(arch::kDirectoryFilled) + ";\n"
           "@%hwx_dn atom.relaxed.gpu.global.cas.b64 %hwx_t2, [%hwx_x], %hwx_g, %hwx_t1;\n}\n}\n" + label + ":\n";
}

}  // namespace

std::string Emitter::page_by_page(const std::vector<Site>& claimed, const std::string& start, bool loads) const
{
    auto sites = claimed;
    std::string words;
    if (options_.directory()) {
        // The directory words of the new pages. They are read here and not beside
        // the claims: most visits of a launch that reads its pages many times
        // find no new page, and there the words would only take registers.
        words = ".reg .b64 %hwx_wd<" + text(sites.size()) + ">, %hwx_dr;\n" + view("u64", "%hwx_dr", offsetof(fs::WaitView, directory));
        for (std::size_t k = 0; k < sites.size(); ++k) {
            sites[k].word = "%hwx_wd" + text(k);
            // A run without a directory: the page is its own number.
            words += "cvt.u64.u32 " + sites[k].word + ", " + sites[k].page + ";\n"
                     "shl.b64 " + sites[k].word + ", " + sites[k].word + ", " + text(arch::kDirectoryPageShift) + ";\n"
                     "setp.ne.and.u64 %hwx_p, %hwx_dr, 0, " + mine(k) + ";\n" + directory_address(sites[k].page) +
                     "@%hwx_p ld.relaxed.gpu.global.u64 " + sites[k].word + ", [%hwx_x];\n";
        }
    }
    const auto counts = options_.cache ? "sub.u32 %hwx_htn, %hwx_cnt, %hwx_msn;\nsub.u32 %hwx_htn, %hwx_htn, %hwx_inn;\n" +
                                             account({"%hwx_msn", "%hwx_htn", "%hwx_inn"})
                                       : account({"%hwx_msn"});
    const auto n = text(sites.size());
    const auto each = [&](const std::function<std::string(std::size_t)>& code) {
        std::string all;
        for (std::size_t k = 0; k < sites.size(); ++k) all += code(k);
        return all;
    };
    // A page that the HBM cache holds is ready now.
    std::string code = words + ".reg .b32 %hwx_rd<" + n + ">, %hwx_msn, %hwx_inn, %hwx_htn;\n" +
                       (options_.stacks ? ".reg .b64 %hwx_en<" + n + ">;\n" : std::string{}) +
                       ".reg .pred %hwx_ms<" + n + ">;\n"
                       "mov.u32 %hwx_msn, 0;\nmov.u32 %hwx_inn, 0;\n";
    const auto at_once = [&](std::size_t k) { return "or.b32 " + ready(k) + ", %hwx_now, " + text(fs::kReadyFlag) + ";\n"; };
    if (options_.cache) {
        code += ".reg .b32 %hwx_set<" + n + ">;\n.reg .b64 %hwx_ck<" + n + ">;\n.reg .pred %hwx_cc, %hwx_in;\n" +
                view("u32", "%hwx_u", offsetof(fs::WaitView, needs)) +
                "and.b32 %hwx_u, %hwx_u, " + text(fs::kWaitNeedsCache) + ";\n"
                "setp.ne.u32 %hwx_cc, %hwx_u, 0;\n"
                "not.pred %hwx_c, %hwx_cc;\n" +
                each([&](std::size_t k) {
                    return at_once(k) +
                           "setp.ne.u32 " + miss(k) + ", 0, 0;\n"
                           "and.b64 %hwx_x, " + sites[k].word + ", " + text(arch::kDirectoryQuietHit) + ";\n"
                           "setp.ne.and.u64 %hwx_p, %hwx_x, " + text(arch::kDirectoryQuietHit) + ", " + mine(k) + ";\n"
                           "or.pred %hwx_c, %hwx_c, %hwx_p;\n";
                }) +
                "vote.sync.any.pred %hwx_c, %hwx_c, %hwx_am;\n"
                "@!%hwx_c bra $L__hbfsim_wv_@n@;\n" +
                // Pages the cache does not hold: one thread installs each
                // (arch::directory_access).
                each([&](std::size_t k) {
                    return "and.b64 %hwx_x, " + sites[k].word + ", " + text(arch::kDirectoryInstalled) + ";\n"
                           "not.pred %hwx_p, %hwx_cc;\n"
                           "setp.eq.or.u64 %hwx_p, %hwx_x, 0, %hwx_p;\n"
                           "and.pred " + miss(k) + ", %hwx_p, " + mine(k) + ";\n" +
                           cache_set(set(k), sites[k].word) + set_address(set(k)) +
                           "and.pred %hwx_p, " + miss(k) + ", %hwx_cc;\n"
                           "mov.b64 " + clock_word(k) + ", 0;\n"
                           "@%hwx_p ld.relaxed.gpu.global.u64 " + clock_word(k) + ", [%hwx_x+" + kClock + "];\n" +
                           directory_address(sites[k].page) +
                           "mov.b64 %hwx_y, " + text(arch::kDirectoryInstalled | arch::kDirectoryReferenced) + ";\n"
                           "@%hwx_p atom.relaxed.gpu.global.or.b64 " + sites[k].word + ", [%hwx_x], %hwx_y;\n";
                }) +
                each([&](std::size_t k) {
                    // Another launch or a prefetch was faster.
                    return "and.pred %hwx_p, " + miss(k) + ", %hwx_cc;\n"
                           "and.b64 %hwx_x, " + sites[k].word + ", " + text(arch::kDirectoryInstalled) + ";\n"
                           "setp.ne.and.u64 %hwx_p, %hwx_x, 0, %hwx_p;\n"
                           "@%hwx_p setp.ne.u32 " + miss(k) + ", 0, 0;\n";
                }) +
                each([&](std::size_t k) {
                    // Resident pages: the first reference since the CLOCK hand
                    // passed, and fills that were not complete.
                    return "not.pred %hwx_p, " + miss(k) + ";\n"
                           "and.pred %hwx_p, %hwx_p, " + mine(k) + ";\n"
                           "and.pred %hwx_h, %hwx_p, %hwx_cc;\n"
                           "and.b64 %hwx_x, " + sites[k].word + ", " + text(arch::kDirectoryFilled) + ";\n"
                           "setp.eq.and.u64 %hwx_in, %hwx_x, 0, %hwx_h;\n"
                           "and.b64 %hwx_x, " + sites[k].word + ", " + text(arch::kDirectoryReferenced) + ";\n"
                           "setp.eq.and.u64 %hwx_h, %hwx_x, 0, %hwx_h;\n" + directory_address(sites[k].page) +
                           "mov.b64 %hwx_y, " + text(arch::kDirectoryReferenced) + ";\n"
                           "@%hwx_h red.relaxed.gpu.global.or.b64 [%hwx_x], %hwx_y;\n" + set_address(set(k)) +
                           "cvt.u32.u64 %hwx_u, " + sites[k].word + ";\n"
                           "bfe.u32 %hwx_u, %hwx_u, " + text(arch::kDirectoryWayShift) + ", 5;\n"
                           "mov.b64 %hwx_y, 1;\n"
                           "shl.b64 %hwx_y, %hwx_y, %hwx_u;\n"
                           "@%hwx_h red.relaxed.gpu.global.or.b64 [%hwx_x+" + kClock + "], %hwx_y;\n" +
                           service(sites[k].page, "$L__hbfsim_wi_@n@_" + text(k)) +
                           fill_in_flight(sites[k].page, sites[k].word, set(k), ready(k));
                });
    } else {
        code += each([&](std::size_t k) {
            return at_once(k) +
                   "mov.pred " + miss(k) + ", " + mine(k) + ";\n";
        });
    }
    // The pages to read take their turns: one for all of them in the pool's
    // queue, and one each in the queue of their stack.
    code += each([&](std::size_t k) { return count_lanes(miss(k), "%hwx_msn"); }) +
            (loads ? skip_if_zero("$L__hbfsim_wzt_@n@") + begin_hidden() + issue_time() : std::string{}) +
            bank_requests(sites, 0, start);
    // Kernels that serve every placement skip what the run's pool does not have.
    const auto without = [](std::size_t field, const std::string& label) {
        return view("u32", "%hwx_u", field) + "setp.eq.u32 %hwx_p, %hwx_u, 0;\n@%hwx_p bra.uni " + label + ";\n";
    };
    if (options_.stacks) {
        code += without(offsetof(fs::WaitView, stack_turn), "$L__hbfsim_wsa_@n@") +
                "{\n.reg .b64 %hwx_v, %hwx_g;\n.reg .b32 %hwx_sv;\n.reg .pred %hwx_sq;\n" +
                view("u32", "%hwx_sv", offsetof(fs::WaitView, stack_turn)) +
                "setp.ne.u32 %hwx_sq, %hwx_sv, 0;\n" + view("u32", "%hwx_w", offsetof(fs::WaitView, take)) +
                "and.b32 %hwx_w, %hwx_w, %hwx_sv;\n"
                "cvt.u64.u32 %hwx_v, %hwx_w;\n"
                "shl.b64 %hwx_g, " + start + ", " + text(fs::kWaitQueueShift) + ";\n" +
                each([&](std::size_t k) {
                    const auto address = "[%hwx_x+" + text(offsetof(fs::Area, stack_queue)) + "]";
                    return stack_address(sites[k].page, sites[k].word) +
                           "and.pred %hwx_p, " + miss(k) + ", %hwx_sq;\n"
                           "mov.b64 " + word_end(k) + ", 0;\n"
                           "@%hwx_p red.relaxed.gpu.global.max.u64 " + address + ", %hwx_g;\n"
                           "@%hwx_p atom.relaxed.gpu.global.add.u64 " + word_end(k) + ", " + address + ", %hwx_v;\n";
                }) + "}\n$L__hbfsim_wsa_@n@:\n";
    }
    code += next_turn(sites, "%hwx_msn", start, options_.banks ? "%hwx_ya" : "") + (counts_words() ? "add.u32 %hbfsim_w_c, %hbfsim_w_c, 5;\n" : "") + turn_end("%hwx_msn", start) + all_turn_end("%hwx_msn", start) +
            each([&](std::size_t k) {
                std::string one = service(sites[k].page, "$L__hbfsim_wl_@n@_" + text(k)) + "mov.u32 %hwx_rk, %hwx_r;\n";
                if (options_.stacks) {
                    // The end of the page's turn at its stack, if that is later.
                    if (options_.banks) one += "mov.u32 %hwx_stack, %hwx_now;\n";
                    one += without(offsetof(fs::WaitView, stack_turn), "$L__hbfsim_wsb_@n@_" + text(k)) +
                           "{\n.reg .b64 %hwx_v, %hwx_g;\n.reg .b32 %hwx_sv;\n.reg .pred %hwx_sq;\n" +
                           view("u32", "%hwx_sv", offsetof(fs::WaitView, stack_turn)) +
                           "setp.ne.and.u32 %hwx_sq, %hwx_sv, 0, " + miss(k) + ";\n"
                           "shl.b64 %hwx_g, " + start + ", " + text(fs::kWaitQueueShift) + ";\n"
                           "setp.gt.u64 %hwx_p, " + word_end(k) + ", %hwx_g;\n"
                           "selp.b64 %hwx_g, " + word_end(k) + ", %hwx_g, %hwx_p;\n" +
                           view("u32", "%hwx_u", offsetof(fs::WaitView, stack_shift)) +
                           "@!%hwx_p shr.u32 %hwx_sv, %hwx_sv, %hwx_u;\n"
                           "cvt.u64.u32 %hwx_v, %hwx_sv;\n"
                           "add.u64 %hwx_g, %hwx_g, %hwx_v;\n"
                           "add.u64 %hwx_g, %hwx_g, " +
                               text(1U << (fs::kWaitQueueShift + fs::kReadyUnitShift - 1)) + ";\n"
                           "shr.u64 %hwx_g, %hwx_g, " + text(fs::kWaitQueueShift + fs::kReadyUnitShift) + ";\n"
                           "cvt.u32.u64 %hwx_u, %hwx_g;\n" +
                           (options_.banks ? "mov.u32 %hwx_stack, %hwx_u;\n" : "") +
                           "sub.u32 %hwx_w, %hwx_u, %hwx_rk;\n"
                           "shl.b32 %hwx_w, %hwx_w, 1;\n"
                           "setp.gt.and.s32 %hwx_p, %hwx_w, 0, %hwx_sq;\n"
                           "@%hwx_p mov.u32 %hwx_rk, %hwx_u;\n}\n$L__hbfsim_wsb_@n@_" + text(k) + ":\n";
                }
                one += "add.u32 %hwx_rk, %hwx_rk, %hwx_svc;\n";
                if (k != 0 && k % kBankSites == 0) one = bank_requests(sites, k, start) + one;
                one += bank_ready(sites, k, start);
                // A page delayed by its bank still consumes one transfer on its stack.
                if (options_.flash) one += flash_ready(sites[k].page, start, miss(k), "@n@_" + text(k));
                return one + "or.b32 %hwx_rk, %hwx_rk, " + text(fs::kReadyFlag) + ";\n"
                             "@" + miss(k) + " mov.u32 " + ready(k) + ", %hwx_rk;\n";
            });
    code += return_turns(sites);
    if (loads) code += end_hidden("%hwx_bl", "%hwx_rk") + "$L__hbfsim_wzt_@n@:\n";
    if (options_.cache) code += "$L__hbfsim_wv_@n@:\n";
    if (loads) code += counts + skip_if_zero("$L__hbfsim_wzp_@n@");
    code += each([&](std::size_t k) {
        const auto lo = "%hwx_lo" + text(k), hi = "%hwx_hi" + text(k);
        return "@" + mine(k) + " mov.u32 " + lo + ", " + ready(k) + ";\n"
               "@" + mine(k) + " mov.u32 " + hi + ", %hwx_ep;\n"
               "mad.wide.u32 %hwx_x, " + sites[k].page + ", 8, %hwx_s;\n"
               "mov.b64 %hwx_y, {" + ready(k) + ", %hwx_ep};\n"
               "@" + mine(k) + " st.relaxed.gpu.global.u64 [%hwx_x], %hwx_y;\n";
    });
    code += loads ? "$L__hbfsim_wzp_@n@:\n" : counts;
    return options_.cache ? code + install(sites) : code;
}

// arch::directory_install for the pages with %hwx_ms: the CLOCK hand takes a
// way, the page's word gets it, and the page that left the way loses its word.
// A few sites at a time, which bounds the registers.
std::string Emitter::install(const std::vector<Site>& sites) const
{
    constexpr std::size_t kTogether = 4;
    const Name pending = indexed("ip"), way = indexed("iw"), passed = indexed("iq"), next = indexed("nx"),
               old = indexed("io");
    const auto n = text(sites.size());
    std::string code = "@!%hwx_cc bra $L__hbfsim_wj_@n@;\n"
                       "{\n.reg .pred %hwx_ip<" + n + ">;\n.reg .b32 %hwx_iw<" + n + ">, %hwx_iq<" + n + ">, %hwx_evn;\n"
                       ".reg .b64 %hwx_nx<" + n + ">, %hwx_io<" + n + ">;\nmov.u32 %hwx_evn, 0;\n";
    for (std::size_t from = 0; from < sites.size(); from += kTogether) {
        const auto to = std::min(from + kTogether, sites.size());
        const auto each = [&](const std::function<std::string(std::size_t)>& one) {
            std::string all;
            for (auto k = from; k < to; ++k) all += one(k);
            return all;
        };
        const auto label = [&](const char* name) { return "$L__hbfsim_" + std::string(name) + "_@n@_" + text(from); };
        code += "setp.ne.u32 %hwx_c, 0, 0;\n" + each([&](std::size_t k) {
                    return "mov.pred " + pending(k) + ", " + miss(k) + ";\n"
                           "mov.u32 " + passed(k) + ", 0;\nmov.u32 " + way(k) + ", 0;\n"
                           "or.pred %hwx_c, %hwx_c, " + miss(k) + ";\n";
                }) +
                "vote.sync.any.pred %hwx_c, %hwx_c, %hwx_am;\n"
                "@!%hwx_c bra " + label("we") + ";\n" + label("wc") + ":\n" +
                // arch::directory_victim on the set's clock word, then the swap.
                each([&](std::size_t k) {
                    return "{\n.reg .b64 %hwx_al, %hwx_rf, %hwx_tn, %hwx_bf;\n"
                           ".reg .b32 %hwx_wy, %hwx_hd, %hwx_vw, %hwx_ps;\n.reg .pred %hwx_fu;\n" +
                           view("u32", "%hwx_wy", offsetof(fs::WaitView, cache_ways)) +
                           "mov.b64 %hwx_al, 1;\nshl.b64 %hwx_al, %hwx_al, %hwx_wy;\nsub.s64 %hwx_al, %hwx_al, 1;\n"
                           "and.b64 %hwx_rf, " + clock_word(k) + ", %hwx_al;\n"
                           "shr.u64 %hwx_x, " + clock_word(k) + ", 32;\n"
                           "cvt.u32.u64 %hwx_hd, %hwx_x;\nand.b32 %hwx_hd, %hwx_hd, 31;\n"
                           "shl.b64 %hwx_tn, %hwx_rf, %hwx_wy;\n"
                           "or.b64 %hwx_tn, %hwx_tn, %hwx_rf;\n"
                           "shr.u64 %hwx_tn, %hwx_tn, %hwx_hd;\n"
                           "not.b64 %hwx_tn, %hwx_tn;\n"
                           "and.b64 %hwx_tn, %hwx_tn, %hwx_al;\n"
                           "setp.eq.u64 %hwx_fu, %hwx_tn, 0;\n"
                           "sub.s64 %hwx_bf, %hwx_tn, 1;\n"
                           "not.b64 %hwx_x, %hwx_tn;\n"
                           "and.b64 %hwx_bf, %hwx_bf, %hwx_x;\n"
                           "selp.b64 %hwx_bf, %hwx_al, %hwx_bf, %hwx_fu;\n"
                           "popc.b64 %hwx_vw, %hwx_bf;\n"
                           "selp.b32 %hwx_vw, 0, %hwx_vw, %hwx_fu;\n"
                           "add.u32 %hwx_vw, %hwx_vw, %hwx_hd;\n"
                           "setp.ge.u32 %hwx_p, %hwx_vw, %hwx_wy;\n"
                           "@%hwx_p sub.u32 %hwx_vw, %hwx_vw, %hwx_wy;\n"
                           "shl.b64 %hwx_bf, %hwx_bf, %hwx_hd;\n"
                           "shr.u64 %hwx_x, %hwx_bf, %hwx_wy;\n"
                           "or.b64 %hwx_bf, %hwx_bf, %hwx_x;\n"
                           "and.b64 %hwx_bf, %hwx_bf, %hwx_al;\n"
                           "not.b64 %hwx_x, %hwx_bf;\n"
                           "and.b64 %hwx_rf, %hwx_rf, %hwx_x;\n"
                           "mov.b64 %hwx_x, 1;\nshl.b64 %hwx_x, %hwx_x, %hwx_vw;\n"
                           "or.b64 %hwx_rf, %hwx_rf, %hwx_x;\n"
                           "not.b64 %hwx_x, %hwx_x;\n"
                           "and.b64 %hwx_bf, %hwx_bf, %hwx_x;\n"
                           "cvt.u32.u64 %hwx_ps, %hwx_bf;\n"
                           "add.u32 %hwx_hd, %hwx_vw, 1;\n"
                           "setp.eq.u32 %hwx_p, %hwx_hd, %hwx_wy;\n"
                           "@%hwx_p mov.u32 %hwx_hd, 0;\n"
                           "cvt.u64.u32 %hwx_x, %hwx_hd;\nshl.b64 %hwx_x, %hwx_x, 32;\n"
                           "or.b64 %hwx_rf, %hwx_rf, %hwx_x;\n"
                           "shr.u64 %hwx_x, " + clock_word(k) + ", 37;\nadd.s64 %hwx_x, %hwx_x, 1;\nshl.b64 %hwx_x, %hwx_x, 37;\n"
                           "or.b64 " + next(k) + ", %hwx_rf, %hwx_x;\n"
                           "@" + pending(k) + " mov.u32 " + way(k) + ", %hwx_vw;\n"
                           "@" + pending(k) + " mov.u32 " + passed(k) + ", %hwx_ps;\n" + set_address(set(k)) +
                           "@" + pending(k) + " atom.relaxed.gpu.global.cas.b64 " + old(k) + ", [%hwx_x+" + kClock + "], " +
                               clock_word(k) + ", " + next(k) + ";\n}\n";
                }) +
                "setp.ne.u32 %hwx_c, 0, 0;\n" + each([&](std::size_t k) {
                    return "setp.ne.and.u64 %hwx_p, " + old(k) + ", " + clock_word(k) + ", " + pending(k) + ";\n"
                           "@" + pending(k) + " mov.b64 " + clock_word(k) + ", " + old(k) + ";\n"
                           "mov.pred " + pending(k) + ", %hwx_p;\n"
                           "or.pred %hwx_c, %hwx_c, %hwx_p;\n";
                }) +
                // together, as the collective operations below need all lanes
                "vote.sync.any.pred %hwx_c, %hwx_c, %hwx_am;\n"
                "@%hwx_c bra " + label("wc") + ";\n" + each([&](std::size_t k) {
                    // The word is complete before the tag names the page, so
                    // whoever evicts the page clears a complete word.
                    return directory_address(sites[k].page) +
                           "shl.b32 %hwx_u, " + way(k) + ", " + text(arch::kDirectoryWayShift) + ";\n"
                           "or.b32 %hwx_u, %hwx_u, " + text(arch::kDirectoryFilled) + ";\n"
                           "cvt.u64.u32 %hwx_y, %hwx_u;\n"
                           "@" + miss(k) + " red.relaxed.gpu.global.or.b64 [%hwx_x], %hwx_y;\n" +
                           tag(next(k), sites[k].word, sites[k].page) +
                           view("u32", "%hwx_w", offsetof(fs::WaitView, cache_ways)) +
                           "mad.lo.u32 %hwx_u, " + set(k) + ", %hwx_w, " + way(k) + ";\n" +
                           view("u64", "%hwx_y", offsetof(fs::WaitView, cache_entries)) +
                           "mad.wide.u32 %hwx_x, %hwx_u, " + text(sizeof(arch::TagEntry)) + ", %hwx_y;\n"
                           // the fill's end in ns, for a directory laid out anew
                           "{\n.reg .b64 %hwx_v;\n"
                           "mov.u64 %hwx_v, %globaltimer;\n"
                           "shr.u64 %hwx_y, %hwx_v, " + text(fs::kReadyUnitShift) + ";\n"
                           "cvt.u32.u64 %hwx_u, %hwx_y;\n"
                           "sub.u32 %hwx_u, " + ready(k) + ", %hwx_u;\n"
                           "shl.b32 %hwx_u, %hwx_u, 1;\nshr.s32 %hwx_u, %hwx_u, 1;\n"
                           "mul.wide.s32 %hwx_y, %hwx_u, " + text(1U << fs::kReadyUnitShift) + ";\n"
                           "add.s64 %hwx_v, %hwx_v, %hwx_y;\n"
                           "@" + miss(k) + " st.relaxed.gpu.global.u64 [%hwx_x+" +
                               text(offsetof(arch::TagEntry, ready_ns)) + "], %hwx_v;\n}\n"
                           "mov.b64 " + old(k) + ", 0;\n"
                           "@" + miss(k) + " atom.relaxed.gpu.global.exch.b64 " + old(k) + ", [%hwx_x+" +
                               text(offsetof(arch::TagEntry, tag)) + "], " + next(k) + ";\n";
                }) +
                each([&](std::size_t k) {
                    return "setp.ne.u64 %hwx_p, " + old(k) + ", 0;\n" + count_lanes("%hwx_p", "%hwx_evn") +
                           "shr.u64 %hwx_y, " + old(k) + ", " + text(arch::kDirectoryPageBits) + ";\n"
                           "setp.ne.u64 %hwx_p, %hwx_y, 0;\n"
                           "sub.s64 %hwx_y, %hwx_y, 1;\n"
                           "shl.b64 %hwx_y, %hwx_y, 3;\n"
                           "add.s64 %hwx_x, %hwx_dr, %hwx_y;\n"
                           "mov.b64 %hwx_y, " + text(static_cast<std::int64_t>(~arch::kDirectoryResidentBits)) + ";\n"
                           "@%hwx_p red.relaxed.gpu.global.and.b64 [%hwx_x], %hwx_y;\n";
                }) +
                // The pages the hand passed must set their CLOCK bit again.
                label("wm") + ":\nsetp.ne.u32 %hwx_c, 0, 0;\n" + each([&](std::size_t k) {
                    return "setp.ne.u32 %hwx_p, " + passed(k) + ", 0;\nor.pred %hwx_c, %hwx_c, %hwx_p;\n";
                }) +
                "vote.sync.any.pred %hwx_c, %hwx_c, %hwx_am;\n"
                "@!%hwx_c bra " + label("we") + ";\n" + each([&](std::size_t k) {
                    std::string loads = "{\n.reg .b64 %hwx_tg<4>, %hwx_v;\n" + view("u32", "%hwx_w", offsetof(fs::WaitView, cache_ways)) +
                                        "mul.lo.u32 %hwx_w, %hwx_w, " + set(k) + ";\n" +
                                        view("u64", "%hwx_v", offsetof(fs::WaitView, cache_entries));
                    std::string clears = "mov.b64 %hwx_v, " + text(static_cast<std::int64_t>(~arch::kDirectoryReferenced)) + ";\n";
                    for (int i = 0; i < 4; ++i) {
                        const auto t = "%hwx_tg" + text(i);
                        loads += "mov.b64 " + t + ", 0;\n"
                                 "setp.ne.u32 %hwx_p, " + passed(k) + ", 0;\n"
                                 "bfind.u32 %hwx_u, " + passed(k) + ";\n"
                                 "{\n.reg .b32 %hwx_z;\nmov.b32 %hwx_z, 1;\nshl.b32 %hwx_z, %hwx_z, %hwx_u;\n"
                                 "not.b32 %hwx_z, %hwx_z;\n"
                                 "@%hwx_p and.b32 " + passed(k) + ", " + passed(k) + ", %hwx_z;\n}\n"
                                 "add.u32 %hwx_u, %hwx_u, %hwx_w;\n"
                                 "mad.wide.u32 %hwx_x, %hwx_u, " + text(sizeof(arch::TagEntry)) + ", %hwx_v;\n"
                                 "@%hwx_p ld.relaxed.gpu.global.u64 " + t + ", [%hwx_x+" +
                                     text(offsetof(arch::TagEntry, tag)) + "];\n";
                        clears += "shr.u64 %hwx_y, " + t + ", " + text(arch::kDirectoryPageBits) + ";\n"
                                  "setp.ne.u64 %hwx_p, %hwx_y, 0;\n"
                                  "sub.s64 %hwx_y, %hwx_y, 1;\nshl.b64 %hwx_y, %hwx_y, 3;\n"
                                  "add.s64 %hwx_x, %hwx_dr, %hwx_y;\n"
                                  "@%hwx_p red.relaxed.gpu.global.and.b64 [%hwx_x], %hwx_v;\n";
                    }
                    return loads + clears + "}\n";
                }) +
                "bra " + label("wm") + ";\n" + label("we") + ":\n";
    }
    return code + "and.b32 %hwx_u, %hwx_am, %hwx_lt;\n"
                  "setp.eq.u32 %hwx_h, %hwx_u, 0;\n"
                  "setp.ne.and.u32 %hwx_h, %hwx_evn, 0, %hwx_h;\n"
                  "mov.u32 %hwx_u, %smid;\n"
                  "and.b32 %hwx_u, %hwx_u, " + text(fs::kWaitSms - 1) + ";\n"
                  "mad.wide.u32 %hwx_y, %hwx_u, " + text(sizeof(fs::Area::wait_pages[0])) + ", %hwx_a;\n"
                  "mov.u32 %hwx_htn, %hwx_evn;\n"
                  "cvt.u64.u32 %hwx_x, %hwx_evn;\n"
                  "@%hwx_h red.relaxed.gpu.global.add.u64 [%hwx_y+" +
                      text(offsetof(fs::Area, wait_pages) + 8 * fs::kWaitCountEvictions) + "], %hwx_x;\n}\n"
                  "$L__hbfsim_wj_@n@:\n";
}

}  // namespace hbfsim::ptx::wait
