#pragma once

// PTX of the FAST in-kernel wait (TransformRequest::fast_wait).
//
// A page that the launch has not touched yet enters the pool's bandwidth queue
// when a warp first loads from it, and is ready one read latency after its
// turn in the queue ends. The warp that claims the page writes that ready time
// into the page's state (fast_settle::PageState); a warp that touches the page
// later reads it from there. Both wait where the data is first needed: the
// cp.async.wait_group that completes a copy, or the first instruction that
// uses an ordinary load. Nothing is added after the kernel.
//
// Cost. A copy site compares its page with the page the same site read last
// (two registers per copy of a commit group) and with the registered pages: no
// memory access and no branch. A commit group with a new page issues atomics
// for all its copies at once. What the kernel has to know about the run stands
// in constant memory (fast_settle::WaitView), so it calls no function and
// loads nothing at its entry. Claims and waits are placed behind the kernel's
// own code.
//
// Order. In the native kernel the first copies of a block follow each other
// within 0.1 us, so its pages are close in the queue. The atomics that find
// out which pages are new take much longer when thousands of warps start. The
// warp therefore takes the turn of its first group with the first copy, for
// the number of pages its address pattern shows, and corrects the number when
// the claims have returned.
//
// Loops over an array. The loads of an unrolled loop stand side by side
// (gather_loads()) and are tested as one: they reach at most two pages, those of
// the first and the last load. The native loop also has the loads of its next
// passes in flight; a load that waits for its page holds them back, although
// their data comes with the same page. A warp that finds a new page in such a loop
// therefore fetches what this pass and the next one read of it into the L2 cache
// while it waits.
//
// Loads apart (Options::each_load). The first use of one of several pending loads
// claims the pages of all of them at once, as without the option: other warps may
// be waiting for their ready times. It sleeps only for the loads that the use
// names. The others' deadlines stay in the registers that held their page numbers,
// until their own first use. Over a forward branch or its label the loads that are
// still open go on with one deadline (%hbfsim_w_k): the later code does not know
// which way a lane came. A loop, call, barrier or return still waits for all.
//
// Zero-injected runs. HBFSim reports native + (run with waits - run without).
// Behind an ordinary load, the first warp that reads a page takes the page's
// turn, and the warps after it look for the ready time it writes, while the
// data is awaited anyway: a run with waits hides this in the wait for the page,
// which is longer. A run without waits therefore leaves it out.
//
// Registers. ptxas estimates how often a block runs from its loop depth. The
// loops behind a new page (a spin, a compare-and-swap) then count as much as the
// kernel's inner loops, and in a kernel that uses nearly all registers it may have,
// the kernel's own values go to memory. fused_moe at 4,096 tokens took four times
// the native time without a single claim. .pragma "frequency 1" tells ptxas that
// this code hardly runs (Options::frequency).
//
// Clock. The other bookkeeping runs with and without waits: looking for new
// pages behind a load, installing pages in the HBM cache, claims behind a copy
// that need more than one round trip. Where it blocks a warp that natively
// would go on (behind a load: after the data has arrived), the warp's deadlines
// move by its time. Otherwise the wait would absorb it and the difference of the
// two runs would come out too small. Behind a copy the data's own latency hides
// the bookkeeping of a plain pool, and nothing is moved. That latency is a few hundred
// ns, the claims of a group can take more. Options::exposed_copies moves the group's
// deadline by all of their time, as if the native kernel went on at once.
//
// Pools (Options). A pool behind a link needs nothing of its own: the queue
// serves the slower of the stacks and the link, and the round trip is part of
// the service time. Where the claims need more than the shared queue, they go
// on page by page (by_page), still without a call:
//   stacks  the page's directory word (arch_pool.hpp) names its stack, which
//           has a queue of its own;
//           Pages in HBM on those stacks (native): a copy notes the 512 bytes
//           it reads of one, and new ones take their turn at the commit
//           (native_parts()). Loads charge such a page as a whole;
//   cache   the word tells whether the HBM cache holds the page. A resident
//           page is ready at once, one whose fill is in flight when the fill
//           ends. Any other page is read from the pool and installed;
//   banks   a bank reads one page after another. Its queue takes the pages
//           beside the pool's queue: one more pair of atomics per new page and
//           no further round trip.
//   flash   the page's own latency, its bank's queue, program windows and the
//           channel's bus (fast_flash.hpp).
// This takes more round trips to memory than the plain claim. They count as
// exposed bookkeeping, for copies too.
//   shared  other clients may use the pool's link: the last warp of a launch
//           asks the link's host for what is left to wait.
//   reads   the L2 cache does not keep this memory (pool key l2_cached): every
//           load is a request of its own, charged for its bytes, whether or
//           not the launch has read the page before.

#include "ptx_memory_op.hpp"

#include <cstddef>
#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace hbfsim::ptx::wait {

// What the emitter has to know about a kernel before it writes the prologue.
struct Plan {
    std::uint32_t depth{1};       // commit groups the kernel's waits tell apart (0: it has no copies)
    std::uint32_t copies{0};      // copies in the largest commit group
    std::set<std::size_t> loops;  // lines inside a loop
    // Branches to a later line and the labels that only such branches reach: a
    // pending load can stay open over them (Options::each_load).
    std::set<std::size_t> forward;
    // The kernel's own registers of 32 and 64 bits and the lines between which
    // each holds a value (about right: see Emitter::keep()).
    struct Register {
        std::string name;
        std::uint32_t bytes{4};
        std::size_t from{0}, to{0};
        std::vector<std::size_t> lines;  // where it stands
    };
    std::vector<Register> registers;
    std::map<std::string, std::uint32_t> nesting;  // loops around each of the kernel's labels
    bool loop_loads{false};       // an ordinary global load lies in a loop
    // Ordinary loads in an innermost loop of tensor-core instructions, by line: the
    // register of each one's last page. Such a loop reads several rows of a matrix
    // at a time, and each row has its page.
    std::map<std::size_t, std::uint32_t> rows;
    std::uint32_t row_registers{0};  // the most in one loop
    // Loads that read on from one register at a constant step, by line (see
    // gather_loads()).
    struct Stream {
        enum Place { Alone, First, Inside, Last };
        std::uint32_t bytes{0};  // what the run of loads reads
        Place place{Alone};      // Alone: not on neighboring lines, or of more than two pages
    };
    std::map<std::size_t, Stream> streams;
    // Braces inside the kernel, by the line that opens them. The code of a wait has a
    // label that the kernel's end jumps back to, which must not stand inside.
    struct Scope {
        std::set<std::string> registers;
        bool ends{false};  // a basic block ends inside
    };
    std::map<std::size_t, Scope> scopes;
    bool copies_before_loops{false};
    bool split{false};            // a copy and its commit in different basic blocks
    std::string refusal;          // why the kernel needs another mode
};
// The line starts or ends a basic block.
bool ends_block(const std::string& line);
// Plans of all entry kernels of a module, by name.
std::map<std::string, Plan> plan_module(const std::string& ptx);
// The module with every basic block of its waiting kernels marked with about how
// often a thread runs it (.pragma "frequency"): by loop depth, and once for blocks
// that Emitter marked as rare. One marked block makes ptxas take those without a
// mark for rare ones, too.
std::string mark_frequencies(const std::string& ptx, const std::map<std::string, Plan>& plans);
// The module with the loads of an unrolled loop side by side: runs of four or
// more loads from one register at a constant step move up to their first one, if
// nothing in between forbids it. ptxas issues such loads together in the native
// kernel; the page tests would keep them apart.
std::string gather_loads(const std::string& ptx);

// The module without the labels of the SASS lifter (sass/lifter: L_ and the address of
// the row, before every instruction) that no statement names. They would end a basic
// block at every instruction.
std::string drop_row_labels(const std::string& ptx);

// What the pool and the run ask for; see "Pools" above.
struct Options {
    std::uint32_t page_shift{12};
    bool count_accesses{false};
    bool stacks{false};
    bool native{false};       // with stacks: pages in HBM are registered, too (WaitView::native_turn)
    bool cache{false};
    bool flash{false};
    bool reads{false};
    bool banks{false};
    bool shared_link{false};  // other clients may use the pool's link
    bool frequency{false};    // the compiler knows .pragma "frequency"
    bool exposed_copies{false};  // see "Clock" above
    bool each_load{false};    // the first use of a load waits for that load only
    std::uint32_t keep{0};    // bytes of the kernel's registers that a claim of new pages keeps in local memory
    [[nodiscard]] bool directory() const { return stacks || cache; }
    [[nodiscard]] bool by_page() const { return directory() || flash; }
};

inline constexpr std::size_t kBankSites = 4;  // sites that bank_requests() serves at a time

class Emitter {
public:
    Emitter() = default;
    Emitter(const Plan& plan, const Options& options)
        : plan_(plan), options_(options), shift_(options.page_shift), count_(options.count_accesses)
    {
    }

    // The source line that the next calls stand before.
    void at_line(std::size_t line) { line_ = line; }
    std::string prologue();
    // A global load. native: the statement that reads the data (the line
    // itself, or its translated form); destinations: the registers it writes;
    // destination_bits: their declared width (0: that of the data). PTX lets a
    // load widen its value into a longer register.
    std::string load(const PtxMemoryOp& op, const std::string& native,
                     const std::vector<std::string>& destinations, bool in_loop, std::uint64_t id,
                     const Plan::Stream& stream = {}, int destination_bits = 0);
    std::string copy(const PtxMemoryOp& op, const std::string& native, bool in_loop, std::uint64_t id);
    std::string commit(const std::string& native, std::uint64_t id);
    // Before a line that ends_block().
    std::string close_block(std::uint64_t id);
    std::string wait_group(const std::string& native, std::uint32_t newest, bool all, std::uint64_t id);
    // Before a line that ends the straight-line region (no names) or uses the
    // loaded registers 'used'.
    std::string settle_loads(std::uint64_t id, const std::set<std::string>& used = {});
    const std::set<std::string>& loaded() const { return loaded_; }
    // Options::each_load, before a line of Plan::forward: the pending loads' latest
    // deadline goes on in one register. Then branch_to() for a branch, join() for a label.
    std::string carry(std::uint64_t id);
    void branch_to(const std::string& label, bool always);
    void join(const std::string& label);
    // Whether a use of 'used' leaves a pending load that it does not need.
    bool needs_part(const std::set<std::string>& used) const;
    // Before the threads return.
    std::string leave(std::uint64_t id);
    // Before the kernel's closing brace.
    std::string finish();

private:
    struct Site {
        // the page, what the claim's atomic returned, the page's directory word
        std::string page, state, word;
    };
    // apart: sites whose deadlines do not count for the group's, but go into
    // their page registers (0: none).
    std::string claim(const std::vector<Site>& sites, const std::string& start, bool copies,
                      const std::set<std::size_t>& apart = {});
    std::string turn_and_ready(const std::vector<Site>& sites, const std::string& start, bool copies) const;
    std::string page_by_page(const std::vector<Site>& sites, const std::string& start, bool loads) const;
    std::string native_parts(std::uint32_t copies) const;
    std::string next_turn(const std::vector<Site>& sites, const std::string& pages, const std::string& start,
                          const std::string& all = {}) const;
    bool carries() const { return options_.each_load && !plan_.forward.empty(); }
    bool counts_words() const { return plan_.copies != 0 || plan_.row_registers != 0 || options_.reads; }
    std::string claim_inputs() const;
    std::string deadline(bool blocked, const std::vector<std::string>& also = {}) const;
    std::string wait_held(std::uint64_t id, const std::set<std::string>& used);
    std::string claim_region(const std::set<std::size_t>& apart, bool data);
    void close_region();
    std::string account(const std::vector<std::string>& counts) const;
    std::string bank_requests(const std::vector<Site>& sites, std::size_t from, const std::string& start) const;
    std::string bank_ready(const std::vector<Site>& sites, std::size_t k, const std::string& start) const;
    std::string bank_address(const Site& site) const;
    std::string all_turn(const std::vector<Site>& sites, const std::string& pages, const std::string& start) const;
    std::string all_turn_end(const std::string& pages, const std::string& start) const;
    std::string return_turns(const std::vector<Site>& sites) const;
    std::pair<std::string, std::string> keep() const;
    std::string rarely(const std::string& code) const;
    std::string page_word(const std::string& page) const;
    // The lanes that ask the pool for site k's page.
    std::string requested(std::size_t k) const { return (options_.by_page() ? "%hwx_ms" : "%hwx_my") + std::to_string(k); }
    std::string install(const std::vector<Site>& sites) const;
    std::string span(bool enter) const;
    std::string launch_slot() const;
    std::string share_link() const;
    std::string read_copy(const PtxMemoryOp& op, const std::string& native, std::uint64_t id);
    std::string request(const PtxMemoryOp& op, const std::string& page, const std::string& sum) const;
    std::string served(const std::string& sum, const std::string& start, bool copies) const;
    std::string claims(std::uint32_t copies);
    std::string first_copy(const PtxMemoryOp& op) const;
    std::string shift();
    std::string read_ahead(const PtxMemoryOp& op, std::uint32_t pass_bytes) const;
    std::string any_open(std::uint32_t newest, bool uncommitted);
    std::string branch_out(const std::string& test, const std::string& code, std::uint64_t id);
    std::string sleep();
    std::string count_access(const PtxMemoryOp& op, const std::string& page) const;

    Plan plan_;
    Options options_;
    std::uint32_t shift_{12};
    bool count_{false};
    std::size_t line_{0};
    std::uint32_t slot_{0};          // copies since the last commit
    std::string region_;             // id of the open region of ordinary loads
    std::vector<Site> region_sites_;
    std::set<std::string> loaded_;
    // The region's sites behind each loaded register, the tests of their values
    // (as data_), and the first site and registers of a run of loads.
    std::map<std::string, std::set<std::size_t>> sites_of_;
    std::vector<std::string> site_data_;
    std::size_t run_first_{0};
    std::set<std::string> run_registers_;
    // Settled loads that no use has waited for yet (Options::each_load).
    struct Held {
        std::string deadline, region;
        std::set<std::string> registers;
    };
    std::vector<Held> held_;
    // Registers whose loads %hbfsim_w_k has the deadline of, here and at labels ahead.
    std::set<std::string> carried_;
    std::map<std::string, std::set<std::string>> ahead_;
    std::string data_;               // tests the value of the region's last load (clock_after)
    std::string cold_;
};

}  // namespace hbfsim::ptx::wait
