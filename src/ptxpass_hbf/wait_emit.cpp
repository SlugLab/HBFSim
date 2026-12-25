#include "wait_emit.hpp"
#include "launch_number.hpp"
#include "wait_ptx.hpp"

#include <hbfsim/arch_pool.hpp>
#include <hbfsim/fast_latency.hpp>
#include <hbfsim/fast_settle.hpp>

#include "../cuda_runtime/device/hbf_device.cuh"

#include <algorithm>
#include <bit>
#include <regex>
#include <sstream>
#include <utility>

namespace hbfsim::ptx::wait {
namespace {

using hbfsim::device::DeviceTimingState;

constexpr std::uint32_t kMostCopies = 24;
constexpr std::uint32_t kMostLoads = 12;
constexpr std::uint32_t kUnit = 1U << (fs::kReadyUnitShift + fs::kWaitQueueShift);  // a ready unit on a queue's clock

// Replaces @n@ by the statement's id and indents the lines.
std::string body(std::string code, const std::string& n)
{
    for (auto at = code.find("@n@"); at != std::string::npos; at = code.find("@n@", at)) {
        code.replace(at, 3, n);
    }
    std::istringstream in(code);
    std::string out, line;
    while (std::getline(in, line)) {
        const auto first = line.find_first_not_of(' ');
        if (first == std::string::npos) continue;
        line.erase(0, first);
        out += (line[0] == '$' ? "" : "    ") + line + "\n";
    }
    return out;
}

std::string queue(std::uint32_t i) { return "%hbfsim_w_q" + text(i); }

// %hwx_ep = fast_settle::epoch_of(the launch's number). 2^32 = 2 modulo 2^32 - 2:
// no division, whose library call would keep values out of uniform registers.
std::string epoch()
{
    std::string code = launch_number("%hwx_x") +
                       "mov.b64 {%hwx_ep, %hwx_u}, %hwx_x;\n"
                       "mul.wide.u32 %hwx_x, %hwx_u, 2;\n"
                       "cvt.u64.u32 %hwx_y, %hwx_ep;\n"
                       "add.s64 %hwx_x, %hwx_x, %hwx_y;\n";
    for (int i = 0; i < 3; ++i) {
        code += "setp.ge.u64 %hwx_p, %hwx_x, 4294967294;\n"
                "@%hwx_p sub.s64 %hwx_x, %hwx_x, 4294967294;\n";
    }
    return code + "cvt.u32.u64 %hwx_ep, %hwx_x;\n"
                  "add.u32 %hwx_ep, %hwx_ep, 1;\n";
}
// %hwx_id: a number that no other warp has while this one runs.
constexpr auto kWarp = "mov.u32 %hwx_id, %smid;\n"
                       "shl.b32 %hwx_id, %hwx_id, 8;\n"
                       "mov.u32 %hwx_u, %warpid;\n"
                       "add.u32 %hwx_id, %hwx_id, %hwx_u;\n";

constexpr auto kScratch = R"(
    .reg .b64 %hwx_x, %hwx_y, %hwx_t0, %hwx_a, %hwx_s, %hwx_st;
    .reg .b32 %hwx_u, %hwx_w, %hwx_nd, %hwx_ep, %hwx_id, %hwx_am, %hwx_lt, %hwx_now, %hwx_ex, %hwx_de;
    .reg .pred %hwx_p, %hwx_h, %hwx_c, %hwx_zr;
)";

// The lanes in %hwx_h have a page the thread has not read before. One lane
// per page claims it: an atomic maximum puts this launch's epoch and the
// warp's number into the page's state, unless the launch has claimed it.
std::string issue(const std::string& page, const std::string& state)
{
    return "selp.b32 %hwx_u, " + page + ", -1, %hwx_h;\n"
           "match.any.sync.b32 %hwx_w, %hwx_u, %hwx_am;\n"
           "and.b32 %hwx_w, %hwx_w, %hwx_lt;\n"
           "setp.eq.and.u32 %hwx_h, %hwx_w, 0, %hwx_h;\n"
           "mad.wide.u32 %hwx_x, " + page + ", 8, %hwx_s;\n"
           "mov.b64 %hwx_y, {%hwx_id, %hwx_ep};\n"
           "@%hwx_h atom.relaxed.gpu.global.max.u64 " + state + ", [%hwx_x], %hwx_y;\n";
}

// %hbfsim_w_d: how many pages after its last page a lane's copy may read
// without a new claim. Where the warp's lanes read consecutive pages, a row
// that runs into the next page finds it claimed by the lane of a later row.
std::string follow(std::uint32_t k)
{
    const auto page = "%hbfsim_w_p" + text(k);
    return "match.any.sync.b32 %hwx_w, " + page + ", %hwx_am;\n"
           "and.b32 %hwx_w, %hwx_w, %hwx_lt;\n"
           "setp.eq.u32 %hwx_p, %hwx_w, 0;\n"
           "vote.sync.ballot.b32 %hwx_w, %hwx_p, %hwx_am;\n"
           "popc.b32 %hwx_w, %hwx_w;\n"
           "redux.sync.min.u32 %hwx_u, " + page + ", %hwx_am;\n"
           "add.u32 %hwx_w, %hwx_w, %hwx_u;\n"
           "redux.sync.max.u32 %hwx_u, " + page + ", %hwx_am;\n"
           "sub.u32 %hwx_w, %hwx_w, %hwx_u;\n"
           "setp.eq.u32 %hwx_p, %hwx_w, 1;\n"
           "sub.u32 %hwx_u, %hwx_u, " + page + ";\n"
           "selp.b32 %hbfsim_w_d" + text(k) + ", %hwx_u, 0, %hwx_p;\n";
}

// %hwx_u = shl(deadline - now, 1): its sign tells whether the deadline is
// ahead, its half is the rest in ready units.
std::string rest(const std::string& done)
{
    return "mov.u64 %hwx_x, %globaltimer;\n"
           "shr.u64 %hwx_x, %hwx_x, " + text(fs::kReadyUnitShift) + ";\n"
           "cvt.u32.u64 %hwx_now, %hwx_x;\n"
           "sub.u32 %hwx_u, %hwx_nd, %hwx_now;\n"
           "shl.b32 %hwx_u, %hwx_u, 1;\n"
           "setp.le.s32 %hwx_p, %hwx_u, 0;\n"
           "@%hwx_p bra " + done + ";\n";
}

// target: the access's page, counted from the first registered page.
std::string page_of(const PtxMemoryOp& op, const std::string& target, std::uint32_t shift)
{
    std::string code, base = op.base_register;
    if (op.offset != 0) {
        code = "add.s64 %hwx_t, " + base + ", " + text(op.offset) + ";\n";
        base = "%hwx_t";
    }
    return code + "shr.u64 %hwx_t, " + base + ", " + text(shift) + ";\n"
                  "cvt.u32.u64 " + target + ", %hwx_t;\n"
                  "sub.u32 " + target + ", " + target + ", %hbfsim_w_first;\n";
}

std::string guard(const PtxMemoryOp& op, const std::string& predicate)
{
    if (op.predicate.empty()) return {};
    const bool negated = op.predicate.starts_with("@!");
    return "and.pred " + predicate + ", " + predicate + ", " + (negated ? "!" : "") +
           op.predicate.substr(negated ? 2 : 1) + ";\n";
}

}  // namespace

std::string later(const std::string& target, const std::string& other)
{
    return "sub.u32 %hwx_u, " + other + ", " + target + ";\n"
           "shl.b32 %hwx_u, %hwx_u, 1;\n"
           "setp.gt.s32 %hwx_p, %hwx_u, 0;\n"
           "setp.eq.or.u32 %hwx_p, " + target + ", 0, %hwx_p;\n"
           "setp.ne.and.u32 %hwx_p, " + other + ", 0, %hwx_p;\n"
           "@%hwx_p mov.u32 " + target + ", " + other + ";\n";
}

std::string turn(const std::string& pages, const std::string& target, const std::string& word_of, std::size_t queue,
                 const std::string& all)
{
    const auto word = "[%hwx_x+" + text(queue) + "]";
    // The leader reserves the entire group on one word. Page numbers can
    // differ across lanes. All sites must use the leader's word and the
    // same pre-reservation snapshot, even if another warp races this group.
    const bool snapshot = !all.empty() || queue == offsetof(fs::Area, all_queue);
    const std::string prior = snapshot
        ? "selp.b32 %hwx_qword, %hwx_qword, 0, %hwx_h;\n"
          "redux.sync.max.u32 %hwx_qword, %hwx_qword, %hwx_am;\n"
          "mad.wide.u32 %hwx_covered_ptr, %hwx_qword, " + text(sizeof(fs::Area::all_queue[0])) + ", %hwx_a;\n"
          "add.u64 %hwx_covered_ptr, %hwx_covered_ptr, " + text(offsetof(fs::Area, all_queue) + sizeof(std::uint64_t)) + ";\n"
          "mov.b64 %hwx_cover_ns, 0;\n"
          "@%hwx_h ld.acquire.gpu.global.u64 %hwx_cover_ns, [%hwx_covered_ptr];\n"
          "@%hwx_h max.u64 %hwx_cover_ns, %hwx_cover_ns, %hwx_y;\n"
          "@%hwx_h shr.u64 %hwx_cover_ns, %hwx_cover_ns, " + text(fs::kReadyUnitShift) + ";\n"
          "cvt.u32.u64 %hwx_cover, %hwx_cover_ns;\n"
          "selp.b32 %hwx_cover, %hwx_cover, 0, %hwx_h;\n"
          "redux.sync.max.u32 %hwx_cover, %hwx_cover, %hwx_am;\n"
        : "";
    return view("u32", "%hwx_u", offsetof(fs::WaitView, word_mask)) +
           "and.b32 %hwx_u, " + word_of + ", %hwx_u;\n"
           "mad.wide.u32 %hwx_x, %hwx_u, " + text(sizeof(fs::Area::wait_queue[0])) + ", %hwx_a;\n"
           + (snapshot ? "mov.b32 %hwx_qword, %hwx_u;\n" : "") +
           "and.b32 %hwx_u, %hwx_am, %hwx_lt;\n"
           "setp.eq.u32 %hwx_h, %hwx_u, 0;\n" + prior +
           "{\n.reg .b64 %hwx_v;\n.reg .b32 %hwx_tk;\n"
           "shl.b64 %hwx_y, %hwx_y, " + text(fs::kWaitQueueShift) + ";\n" +
           view("u32", "%hwx_u", offsetof(fs::WaitView, turn)) +
           view("u32", "%hwx_tk", offsetof(fs::WaitView, take)) +
           "setp.ne.and.u32 %hwx_p, %hwx_u, 0, %hwx_h;\n"
           "@%hwx_p red.relaxed.gpu.global.max.u64 " + word + ", %hwx_y;\n"
           "and.b32 %hwx_u, %hwx_u, %hwx_tk;\n"
           "mul.wide.u32 %hwx_v, " + pages + ", %hwx_u;\n" +
           (all.empty() ? std::string{}
                        : "@%hwx_p red.relaxed.gpu.global.max.u64 [%hwx_x+" + text(offsetof(fs::Area, all_queue)) + "], %hwx_y;\n"
                          "mov.b64 " + all + ", %hwx_y;\n"
                          "@%hwx_p atom.relaxed.gpu.global.add.u64 " + all + ", [%hwx_x+" + text(offsetof(fs::Area, all_queue)) + "], %hwx_v;\n") +
           "@%hwx_p atom.relaxed.gpu.global.add.u64 %hwx_y, " + word + ", %hwx_v;\n"
           "mov.b64 " + target + ", %hwx_y;\n}\n";
}

std::string turn_end(const std::string& pages, const std::string& start)
{
    // Behind other requests the turn takes the pages' time on the word, else
    // on the pool.
    return "shr.u64 %hwx_y, %hwx_y, " + text(fs::kWaitQueueShift + fs::kReadyUnitShift) + ";\n"
           "cvt.u32.u64 %hwx_u, %hwx_y;\n"
           "selp.b32 %hwx_u, %hwx_u, 0, %hwx_h;\n"
           "redux.sync.max.u32 %hwx_r, %hwx_u, %hwx_am;\n"
           "shr.u64 %hwx_x, " + start + ", " + text(fs::kReadyUnitShift) + ";\n"
           "cvt.u32.u64 %hwx_w, %hwx_x;\n"
           "sub.u32 %hwx_w, %hwx_r, %hwx_w;\n"
           "shl.b32 %hwx_w, %hwx_w, 1;\n"
           "setp.le.s32 %hwx_p, %hwx_w, 0;\n" + view("u32", "%hwx_u", offsetof(fs::WaitView, turn)) +
           "mul.wide.u32 %hwx_x, " + pages + ", %hwx_u;\n" +
           view("u32", "%hwx_u", offsetof(fs::WaitView, word_shift)) +
           "@%hwx_p shr.u64 %hwx_x, %hwx_x, %hwx_u;\n"
           "add.s64 %hwx_x, %hwx_x, " + text(1U << (fs::kWaitQueueShift + fs::kReadyUnitShift - 1)) + ";\n"
           "shr.u64 %hwx_x, %hwx_x, " + text(fs::kWaitQueueShift + fs::kReadyUnitShift) + ";\n"
           "cvt.u32.u64 %hwx_u, %hwx_x;\n"
           "add.u32 %hwx_r, %hwx_r, %hwx_u;\n";
}

std::string service(const std::string& page, const std::string& done)
{
    // The table's entry (fast_latency::entry_index, selector in %hwx_sl) is
    // the page's service on an idle pool, its own transfer included.
    return view("u32", "%hwx_svc", offsetof(fs::WaitView, service)) +
           "@!%hwx_tb bra " + done + ";\n"
           "{\n.reg .b64 %hwx_z, %hwx_i;\n"
           "cvt.u64.u32 %hwx_i, " + page + ";\n"
           "shr.u64 %hwx_z, %hwx_sl, 16;\n"
           "cvt.u32.u64 %hwx_u, %hwx_z;\n"
           "and.b32 %hwx_u, %hwx_u, 255;\n"
           "shr.u64 %hwx_i, %hwx_i, %hwx_u;\n"
           "shr.u64 %hwx_z, %hwx_sl, 8;\n"
           "and.b64 %hwx_z, %hwx_z, 255;\n"
           "and.b64 %hwx_i, %hwx_i, %hwx_z;\n"
           "and.b64 %hwx_z, %hwx_sl, 1;\n"
           "mul.lo.s64 %hwx_z, %hwx_z, " + text(hbfsim::fast_latency::kMaxClasses) + ";\n"
           "add.s64 %hwx_i, %hwx_i, %hwx_z;\n"
           "shl.b64 %hwx_i, %hwx_i, 3;\n"
           "add.s64 %hwx_i, %hwx_i, %hwx_a;\n"
           "ld.relaxed.gpu.global.u64 %hwx_i, [%hwx_i+" +
               text(offsetof(fs::Area, latency) + hbfsim::fast_latency::kEntriesOffset) + "];\n"
           "and.b64 %hwx_i, %hwx_i, " + text(hbfsim::fast_latency::kLatencyMask) + ";\n" +
           view("u32", "%hwx_u", offsetof(fs::WaitView, transfer)) +
           "cvt.u64.u32 %hwx_z, %hwx_u;\n"
           "sub.s64 %hwx_i, %hwx_i, %hwx_z;\n"
           "add.s64 %hwx_i, %hwx_i, " + text(1U << (fs::kReadyUnitShift - 1)) + ";\n"
           "shr.u64 %hwx_i, %hwx_i, " + text(fs::kReadyUnitShift) + ";\n"
           "cvt.u32.u64 %hwx_svc, %hwx_i;\n}\n" + done + ":\n";
}
// target: the SM's entry of the access counters (fast_settle::AccessBySm).
std::string by_sm(const std::string& target)
{
    return "mov.u32 %hwx_u, %smid;\n"
           "and.b32 %hwx_u, %hwx_u, " + text(fs::kWaitSms - 1) + ";\n"
           "mov.u64 " + target + ", " + std::string(fs::kAccessBySmSymbol) + ";\n"
           "mad.wide.u32 " + target + ", %hwx_u, " + text(sizeof(fs::AccessBySm)) + ", " + target + ";\n";
}


bool ends_block(const std::string& line)
{
    static const std::regex end(
        R"(^\s*[$A-Za-z_][A-Za-z0-9_$]*:|(^|[\s;}])(@!?%[A-Za-z0-9_$]+\s+)?(bra|brx|ret|exit|call)\b)");
    return std::regex_search(line, end);
}

namespace {

constexpr std::size_t kLeastRun = 4;
constexpr std::int64_t kLongestStep = 512, kSmallestPage = 4096;

std::vector<std::string> registers(const std::string& text)
{
    static const std::regex name(R"(%[A-Za-z_$][A-Za-z0-9_$]*)");
    return {std::sregex_token_iterator(text.begin(), text.end(), name), {}};
}

// The operands that a statement writes.
std::string written(const std::string& line)
{
    static const std::regex target(R"(^\s*(?:@!?%\S+\s+)?[a-z][\w.:]*\s+(\{[^}]*\}|[^,;]*))");
    std::smatch m;
    return std::regex_search(line, m, target) ? m[1].str() : line;
}

bool contains(const std::vector<std::string>& names, const std::string& name)
{
    return std::find(names.begin(), names.end(), name) != names.end();
}

// A load that may change places with other loads and with arithmetic.
bool plain_load(const PtxMemoryOp& op, const std::string& line)
{
    static const std::regex ordered(R"(\.(volatile|relaxed|acquire|mmio)\b)");
    return op.kind == AccessKind::Read && op.predicate.empty() && op.opcode.starts_with("ld.") &&
           !std::regex_search(op.opcode, ordered) && !contains(registers(written(line)), op.base_register);
}

}  // namespace

std::string drop_row_labels(const std::string& ptx)
{
    static const std::regex row(R"(^L_[0-9a-f]{4,}:$)"), name(R"(\bL_[0-9a-f]{4,}\b)");
    std::set<std::string> named;
    bool rows = false;
    std::istringstream input(ptx);
    for (std::string line; std::getline(input, line);) {
        if (line.starts_with("L_") && std::regex_match(line, row)) {
            rows = true;
            continue;
        }
        if (line.find("L_") == std::string::npos) continue;
        for (std::sregex_iterator at(line.begin(), line.end(), name), end; at != end; ++at) named.insert(at->str());
    }
    if (!rows) return ptx;
    std::string out;
    out.reserve(ptx.size());
    std::istringstream again(ptx);
    for (std::string line; std::getline(again, line);) {
        if (line.starts_with("L_") && std::regex_match(line, row) && !named.contains(line.substr(0, line.size() - 1))) continue;
        out += line + "\n";
    }
    return out;
}

std::string gather_loads(const std::string& ptx)
{
    // What no load moves across: other accesses to memory, synchronization, clocks.
    static const std::regex fixed(R"(^\s*(@!?%\S+\s+)?(st|atom|red|membar|fence|bar|barrier|mbarrier|call|cp|ld|ldu|su\w*|tex|tld4|prefetch\w*|nanosleep|discard|applypriority|vote|shfl)\b|%clock|%globaltimer|[{}]\s*$|^\s*\{)");
    static const std::regex own_space(R"(^\s*(@!?%\S+\s+)?(ld|st)\.(param|shared|local|const)\b)");
    struct Run {
        std::int64_t next{0}, step{0};
        std::vector<std::size_t> lines;
    };
    std::vector<std::string> lines;
    std::istringstream input(ptx);
    for (std::string line; std::getline(input, line);) lines.push_back(line);
    std::map<std::size_t, std::vector<std::size_t>> behind;  // a run's first load: its others
    std::set<std::size_t> moved;
    std::map<std::string, Run> open;
    const auto close = [&](Run& run) {
        if (run.lines.size() >= kLeastRun && run.step > 0 && run.step <= kLongestStep &&
            static_cast<std::int64_t>(run.lines.size()) * run.step + 16 <= kSmallestPage) {
            behind[run.lines.front()] = {run.lines.begin() + 1, run.lines.end()};
            moved.insert(run.lines.begin() + 1, run.lines.end());
        }
        run = {};
    };
    const auto close_all = [&] {
        for (auto& [base, run] : open) close(run);
        open.clear();
    };
    for (std::size_t i = 0; i < lines.size(); ++i) {
        auto line = lines[i];
        if (const auto at = line.find("//"); at != std::string::npos) line.erase(at);
        const auto last = line.find_last_not_of(" \t\r");
        if (last == std::string::npos || line.find(".loc") != std::string::npos) continue;
        const auto op = parse_memory_op(line);
        if (op && plain_load(*op, line)) {
            auto& run = open[op->base_register];
            const auto offset = static_cast<std::int64_t>(op->offset);
            const auto targets = registers(written(line));
            // It can stand beside the run's first load if nothing in between
            // uses its targets or changes the address.
            const bool free = std::all_of(lines.begin() + (run.lines.empty() ? i : run.lines.front() + 1), lines.begin() + i,
                                          [&](const std::string& other) {
                                              const auto used = registers(other);
                                              return std::none_of(targets.begin(), targets.end(),
                                                                  [&](const auto& t) { return contains(used, t); }) &&
                                                     !contains(registers(written(other)), op->base_register);
                                          });
            const bool goes_on = free && !run.lines.empty() &&
                                 (run.lines.size() == 1 || run.next == offset);
            if (!goes_on) close(run);
            run.step = run.lines.size() == 1 ? offset - run.next : run.step;
            run.next = offset + run.step;
            run.lines.push_back(i);
            continue;
        }
        if (line[last] != ';' || ends_block(line) ||
            (std::regex_search(line, fixed) && !std::regex_search(line, own_space))) {
            close_all();
        }
    }
    close_all();
    if (moved.empty()) return ptx;
    std::string out;
    out.reserve(ptx.size() + 1);
    for (std::size_t i = 0; i < lines.size(); ++i) {
        if (moved.contains(i)) continue;
        out += lines[i] + "\n";
        if (const auto run = behind.find(i); run != behind.end()) {
            for (const auto l : run->second) out += lines[l] + "\n";
        }
    }
    return out;
}

std::map<std::string, Plan> plan_module(const std::string& ptx)
{
    static const std::regex function(R"(\.(entry|func)\s+(?:\([^(){};]*\)\s*)?([A-Za-z0-9_$.]+))");
    static const std::regex label(R"(^\s*([$A-Za-z_][A-Za-z0-9_$]*):)");
    static const std::regex branch(R"((?:^|\s)bra(?:\.uni)?\s+([$A-Za-z_][A-Za-z0-9_$]*)\s*;)");
    static const std::regex commit(R"(^\s*cp\.async\.commit_group\s*;)");
    static const std::regex group(R"(^\s*cp\.async\.wait_group\s+(\d+)\s*;)");
    std::map<std::string, Plan> plans;
    std::string name, line;
    bool entry = false;
    int depth = 0;
    std::size_t number = 0;
    std::uint32_t copies = 0;
    std::map<std::string, std::size_t> labels;
    std::vector<std::size_t> loads, copy_lines, tiles;       // tiles: tensor-core instructions
    std::vector<std::pair<std::size_t, std::size_t>> spans;  // loops: first and last line
    std::vector<std::pair<std::size_t, std::string>> branches;
    bool indexed = false;                                    // a branch over a table of labels
    std::size_t scope = 0;                                   // the line that opened a brace inside the kernel
    std::map<std::string, std::uint32_t> families;           // register name prefix: bytes
    std::map<std::string, Plan::Register> values;
    std::map<std::string, bool> used_first;
    // The basic block's last loads that go on from one register at one step.
    struct Run {
        std::string base;
        std::int64_t next{0}, step{0};
        std::vector<std::size_t> lines;
    } run;
    const auto close_run = [&](Plan& plan) {
        const auto count = run.lines.size();
        const auto bytes = static_cast<std::int64_t>(count) * run.step;
        if (count >= kLeastRun && run.step > 0 && run.step <= kLongestStep) {
            const bool together = run.lines.back() - run.lines.front() == count - 1 && bytes + 16 <= kSmallestPage;
            for (const auto l : run.lines) {
                plan.streams[l] = {static_cast<std::uint32_t>(bytes), !together               ? Plan::Stream::Alone
                                                                      : l == run.lines.front() ? Plan::Stream::First
                                                                      : l == run.lines.back()  ? Plan::Stream::Last
                                                                                               : Plan::Stream::Inside};
            }
        }
        run = {};
    };
    std::istringstream input(ptx);
    while (std::getline(input, line)) {
        ++number;
        if (const auto at = line.find("//"); at != std::string::npos) line.erase(at);
        std::smatch m;
        if (depth == 0 && std::regex_search(line, m, function)) {
            entry = m[1] == "entry";
            name = m[2];
            copies = 0;
            labels.clear();
            loads.clear();
            copy_lines.clear();
            tiles.clear();
            spans.clear();
            branches.clear();
            indexed = false;
            families.clear();
            values.clear();
            used_first.clear();
        }
        if (depth > 0 && entry && !name.empty()) {
            auto& plan = plans[name];
            const auto op = parse_memory_op(line);
            if (op && op->kind == AccessKind::Read) {
                if (op->opcode.starts_with("cp.async")) {
                    plan.copies = std::max(plan.copies, ++copies);
                    copy_lines.push_back(number);
                } else {
                    loads.push_back(number);
                    const auto offset = static_cast<std::int64_t>(op->offset);
                    if (!plain_load(*op, line)) close_run(plan);
                    if (run.lines.size() == 1 && run.base == op->base_register) {
                        run.step = offset - run.next;
                        run.next = offset;
                    } else if (run.lines.empty() || run.base != op->base_register || run.next != offset) {
                        close_run(plan);
                        run.base = op->base_register;
                        run.next = offset;
                    }
                    run.lines.push_back(number);
                    run.next += run.step;
                }
            } else if (std::regex_search(line, commit)) {
                copies = 0;
            } else if (std::regex_search(line, m, group)) {
                plan.depth = std::max<std::uint32_t>(plan.depth, std::stoul(m[1].str()) + 1);
            } else if (std::regex_search(line, m, label)) {
                labels[m[1]] = number;
            }
            if (line.find("mma.sync") != std::string::npos) tiles.push_back(number);
            static const std::regex declaration(R"(^\s*\.reg\s+\.[a-z](32|64)\s+(%[A-Za-z_$]+)<)");
            if (std::regex_search(line, m, declaration)) {
                families[m[2]] = m[1] == "64" ? 8 : 4;
            } else if (line.find('%') != std::string::npos && line.find(".reg") == std::string::npos) {
                const auto target = registers(written(line));
                for (const auto& name : registers(line)) {
                    const auto family = families.find(name.substr(0, name.find_last_not_of("0123456789") + 1));
                    if (family == families.end()) continue;
                    auto& value = values[name];
                    if (value.lines.empty()) {
                        value = {name, family->second, number, number, {}};
                        used_first[name] = !contains(target, name);
                    }
                    value.to = number;
                    value.lines.push_back(number);
                }
            }
            static const std::regex brace(R"(^\s*\{)"), sync(R"((^|[\s;}])(bar|barrier|membar|fence)\b|cp\.async\.wait_)");
            if (depth == 1) scope = std::regex_search(line, brace) ? number : 0;
            if (scope != 0) {
                auto& inside = plan.scopes[scope];
                for (const auto& name : registers(line)) inside.registers.insert(name);
                inside.ends = inside.ends || ends_block(line) || std::regex_search(line, sync);
            }
            if (copies != 0 && ends_block(line)) {
                plan.split = true;
                copies = 0;
            }
            if (ends_block(line)) close_run(plan);
            indexed = indexed || line.find("brx") != std::string::npos;
            if (std::regex_search(line, m, branch)) {
                branches.emplace_back(number, m[1]);
                if (const auto to = labels.find(m[1]); to != labels.end()) {
                    for (auto i = to->second; i <= number; ++i) plan.loops.insert(i);
                    spans.emplace_back(to->second, number);
                }
            }
            if (plan.copies > kMostCopies) plan.refusal = "too_many_copies_in_a_group";
        }
        for (const char c : line) {
            if (c == '{') {
                ++depth;
            } else if (c == '}' && --depth == 0 && !name.empty()) {
                if (entry) {
                    auto& plan = plans[name];
                    if (plan.copies == 0) plan.depth = 0;
                    if (!indexed) {
                        const auto head = [&](std::size_t l) {
                            return std::any_of(spans.begin(), spans.end(), [&](const auto& s) { return s.first == l; });
                        };
                        for (const auto& [text, line] : labels) if (!head(line)) plan.forward.insert(line);
                        for (const auto& [at, to] : branches) {
                            const auto target = labels.find(to);
                            if (target != labels.end() && target->second > at && !head(target->second)) plan.forward.insert(at);
                        }
                    }
                    for (const auto& [text, line] : labels) {
                        std::set<std::size_t> heads;  // a loop with several ways back is one
                        for (const auto& [first, last] : spans) {
                            if (first <= line && line <= last) heads.insert(first);
                        }
                        plan.nesting[text] = static_cast<std::uint32_t>(heads.size());
                    }
                    const auto in_loop = [&](std::size_t l) { return plan.loops.contains(l); };
                    plan.copies_before_loops = !std::all_of(copy_lines.begin(), copy_lines.end(), in_loop);
                    // A value that a loop takes from outside, or from its last
                    // pass, lives until the loop ends. Inner loops first.
                    std::sort(spans.begin(), spans.end(), [](const auto& a, const auto& b) {
                        return a.second - a.first < b.second - b.first;
                    });
                    std::map<std::pair<std::size_t, std::size_t>, std::uint32_t> rows;
                    for (const auto l : loads) {
                        const auto within = [](std::size_t at) {
                            return [at](const auto& s) { return s.first <= at && at <= s.second; };
                        };
                        const auto loop = std::find_if(spans.begin(), spans.end(), within(l));
                        if (loop == spans.end() ||
                            std::none_of(tiles.begin(), tiles.end(), [&](std::size_t t) { return within(t)(*loop); })) continue;
                        plan.rows[l] = rows[*loop]++;
                        plan.row_registers = std::max(plan.row_registers, rows[*loop]);
                    }
                    plan.loop_loads = std::any_of(loads.begin(), loads.end(),
                                                  [&](std::size_t l) { return in_loop(l) && !plan.rows.contains(l); });
                    for (auto& [text, value] : values) {
                        for (const auto& [first, last] : spans) {
                            const bool inside = std::any_of(value.lines.begin(), value.lines.end(),
                                                            [&](std::size_t l) { return l >= first && l <= last; });
                            if (!inside) continue;
                            if (value.from < first) value.to = std::max(value.to, last);
                            if (value.from >= first && used_first[text]) {
                                value.from = first;
                                value.to = std::max(value.to, last);
                            }
                        }
                        plan.registers.push_back(value);
                    }
                }
                name.clear();
            }
        }
    }
    return plans;
}

std::string mark_frequencies(const std::string& ptx, const std::map<std::string, Plan>& plans)
{
    static const std::regex entry(R"(\.entry\s+([A-Za-z0-9_$.]+))"), label(R"(^\s*(\$[\w$]+)\s*:)"),
        fork(R"(^\s*@!?%[\w$]+\s+bra(?:\.uni)?\s)"), visit(R"(\$L__hbfsim_w([xb])_(\w+))");
    constexpr std::string_view rare = ".pragma \"frequency 1\";";
    const auto times = [](std::uint32_t loops) {
        std::uint32_t f = 10;
        for (std::uint32_t i = 0; i < std::min(loops, 4U); ++i) f *= 30;
        return f;
    };
    std::vector<std::string> lines;
    std::istringstream input(ptx);
    for (std::string line; std::getline(input, line);) lines.push_back(line);
    std::string out;
    const Plan* plan = nullptr;
    int depth = 0;
    std::uint32_t now = 0, added = 0;
    bool seldom = false;
    std::map<std::string, std::uint32_t> sites;  // how often the code around a site runs
    for (std::size_t i = 0; i < lines.size(); ++i) {
        const auto& line = lines[i];
        out += line + "\n";
        std::smatch m;
        if (depth == 0 && std::regex_search(line, m, entry)) {
            const auto found = plans.find(m[1]);
            plan = found == plans.end() ? nullptr : &found->second;
            now = times(0);
            seldom = false;
            sites.clear();
        }
        if (depth > 0 && plan != nullptr) {
            const auto mark = [&] { out += ".pragma \"frequency " + text(now) + "\";\n"; };
            if (line.find(':') != std::string::npos && std::regex_search(line, m, label)) {
                const std::string name = m[1];
                if (const auto own = plan->nesting.find(name); own != plan->nesting.end()) now = times(own->second);
                if (std::regex_match(name, m, visit)) {
                    // Out of line (x) the code runs as often as where it returns to (b).
                    if (m[1] == "b") sites[m[2]] = now;
                    else if (const auto site = sites.find(m[2]); site != sites.end()) now = site->second;
                }
                seldom = i + 1 < lines.size() && lines[i + 1] == rare;
                if (!seldom) mark();
            } else if (!seldom && line.find("bra") != std::string::npos && std::regex_search(line, fork)) {
                out += "$L__hbfsim_fq_" + text(added++) + ":\n";
                mark();
            }
        }
        for (const char c : line) depth += c == '{' ? 1 : c == '}' ? -1 : 0;
    }
    return out;
}

std::string Emitter::prologue()
{
    // An empty view is right for a module that no run has bound: its loads
    // keep native timing. In a bound module it means that this run has no
    // settle area for the module, so nothing it did would be modeled: trap.
    // The same holds for a pool whose claims the kernel was not built with.
    const std::uint32_t built = (options_.cache ? fs::kWaitNeedsCache : 0U) |
                                (options_.stacks ? fs::kWaitNeedsStacks : 0U) |
                                (options_.reads ? fs::kWaitNeedsReads : 0U) |
                                (options_.banks ? fs::kWaitNeedsBanks : 0U) |
                                (options_.shared_link ? fs::kWaitNeedsLink : 0U) |
                                (options_.native ? fs::kWaitNeedsNative : 0U);
    std::string code = "// HBFSim FAST wait: deadlines of the commit groups, last page of each copy\n";
    if (plan_.depth != 0) code += ".reg .b32 %hbfsim_w_q<" + text(plan_.depth) + ">;\n";
    if (plan_.copies != 0) {
        code += ".reg .b32 %hbfsim_w_m, %hbfsim_w_n, %hbfsim_w_f, %hbfsim_w_p<" + text(plan_.copies) +
                ">, %hbfsim_w_d<" + text(plan_.copies) + ">;\n"
                ".reg .b64 %hbfsim_w_b;\nmov.b32 %hbfsim_w_n, 0;\n" + view("u32", "%hbfsim_w_f", offsetof(fs::WaitView, early_turn));
    }
    if (options_.reads) {
        code += ".reg .b32 %hbfsim_w_bt, %hbfsim_w_pg;\n.reg .b64 %hbfsim_w_rt;\nmov.b32 %hbfsim_w_bt, 0;\nmov.b64 %hbfsim_w_rt, 0;\n";
    }
    if (plan_.split) code += ".reg .b32 %hbfsim_w_o;\nmov.b32 %hbfsim_w_o, 0;\n";
    if (plan_.loop_loads) code += ".reg .b32 %hbfsim_w_l;\nmov.b32 %hbfsim_w_l, -1;\n";
    if (plan_.row_registers != 0) code += ".reg .b32 %hbfsim_w_r<" + text(plan_.row_registers) + ">;\n";
    for (std::uint32_t i = 0; i < plan_.row_registers; ++i) code += "mov.b32 %hbfsim_w_r" + text(i) + ", -1;\n";
    if (carries()) code += ".reg .b32 %hbfsim_w_k;\nmov.b32 %hbfsim_w_k, 0;\n";
    for (std::uint32_t i = 0; i < plan_.depth; ++i) code += "mov.b32 " + queue(i) + ", 0;\n";
    for (std::uint32_t i = 0; i < plan_.copies; ++i) code += "mov.b32 %hbfsim_w_p" + text(i) + ", -1;\nmov.b32 %hbfsim_w_d" + text(i) + ", 0;\n";
    if (options_.keep != 0) code += ".local .align 8 .b8 __hbfsim_kept[" + text(options_.keep) + "];\n";
    if (count_) code += ".reg .b32 %hbfsim_w_cn, %hbfsim_w_cb;\nmov.b32 %hbfsim_w_cn, 0;\nmov.b32 %hbfsim_w_cb, 0;\n";
    // The warp's word of the bandwidth queue. The same warp of consecutive
    // blocks uses consecutive words: the warps of a block may read different
    // numbers of pages, and each word must get its share of each.
    code += ".reg .b32 %hbfsim_w_first, %hbfsim_w_pages;\n" +
            view("u32", "%hbfsim_w_first", offsetof(fs::WaitView, first_page)) +
            view("u32", "%hbfsim_w_pages", offsetof(fs::WaitView, pages));
    if (counts_words()) {
        code += ".reg .b32 %hbfsim_w_c;\n"
                "{\n.reg .b32 %hwx_u;\n"
                "mov.u32 %hbfsim_w_c, %tid.x;\nshr.u32 %hbfsim_w_c, %hbfsim_w_c, 5;\nmul.lo.u32 %hbfsim_w_c, %hbfsim_w_c, 9;\n"
                "mov.u32 %hwx_u, %ctaid.x;\nadd.u32 %hbfsim_w_c, %hbfsim_w_c, %hwx_u;\n"
                "mov.u32 %hwx_u, %ctaid.y;\nadd.u32 %hbfsim_w_c, %hbfsim_w_c, %hwx_u;\n}\n";
    }
    code += "{\n.reg .b64 %hwx_x;\n.reg .b32 %hwx_u;\n.reg .pred %hwx_p;\n" +
            view("u64", "%hwx_x", offsetof(fs::WaitView, generation)) +
            view("u32", "%hwx_u", offsetof(fs::WaitView, page_shift)) +
            "setp.ne.u64 %hwx_p, %hwx_x, 0;\n"
            "setp.eq.and.u32 %hwx_p, %hwx_u, " + text(shift_) + ", %hwx_p;\n" +
            view("u32", "%hwx_u", offsetof(fs::WaitView, needs)) +
            "and.b32 %hwx_u, %hwx_u, " + text(~built) + ";\n"
            "setp.eq.and.u32 %hwx_p, %hwx_u, 0, %hwx_p;\n"
            "@%hwx_p bra $L__hbfsim_w_bound;\n"
            "ld.global.u64 %hwx_x, [__hbfsim_control];\n"
            "setp.eq.u64 %hwx_p, %hwx_x, 0;\n"
            "@%hwx_p bra $L__hbfsim_w_bound;\n"
            "trap;\n"
            "$L__hbfsim_w_bound:\n}\n";
    if (options_.flash) code += span(true);
    if (options_.shared_link) {
        code += ".reg .b32 %hbfsim_w_pn;\nmov.b32 %hbfsim_w_pn, 0;\n"
                "{\n.reg .b64 %hwx_x, %hwx_y;\n.reg .b32 %hwx_u, %hwx_w;\n.reg .pred %hwx_p;\n" + launch_slot() +
                "activemask.b32 %hwx_u;\nmov.u32 %hwx_w, %lanemask_lt;\nand.b32 %hwx_u, %hwx_u, %hwx_w;\n"
                "setp.eq.and.u32 %hwx_p, %hwx_u, 0, %hwx_p;\n"
                "mov.u64 %hwx_y, %globaltimer;\nnot.b64 %hwx_y, %hwx_y;\n"
                "@%hwx_p red.relaxed.gpu.global.max.u64 [%hwx_x+" + text(offsetof(fs::LaunchSlot, start)) + "], %hwx_y;\n}\n";
    }
    slot_ = 0;
    region_.clear();
    region_sites_.clear();
    loaded_.clear();
    sites_of_.clear();
    site_data_.clear();
    held_.clear();
    carried_.clear();
    ahead_.clear();
    cold_.clear();
    return body(code, "0");
}

// Access accounting: one access and its bytes per lane that reads inside the
// registered pages.
std::string Emitter::count_access(const PtxMemoryOp& op, const std::string& page) const
{
    if (!count_ || op.source_size == "0") return {};
    const auto bytes = op.source_size.empty() ? text(op.bytes) : op.source_size;
    return "{\n.reg .pred %hwx_in;\nsetp.lt.u32 %hwx_in, " + page + ", %hbfsim_w_pages;\n" + guard(op, "%hwx_in") +
           (bytes.starts_with("%") ? "setp.ne.and.u32 %hwx_in, " + bytes + ", 0, %hwx_in;\n" : std::string{}) +
           "@%hwx_in add.u32 %hbfsim_w_cn, %hbfsim_w_cn, 1;\n"
           "@%hwx_in add.u32 %hbfsim_w_cb, %hbfsim_w_cb, " + bytes + ";\n}\n";
}

std::string Emitter::copy(const PtxMemoryOp& op, const std::string& native, bool in_loop, std::uint64_t id)
{
    const auto k = text(slot_);
    if (options_.reads) return read_copy(op, native, id);
    std::string code = "{ // HBFSim FAST wait: copy @n@\n"
                       ".reg .b64 %hwx_t;\n.reg .b32 %hwx_pg, %hwx_d;\n.reg .pred %hwx_c;\n";
    if (slot_ == 0) code += "mov.b32 %hbfsim_w_m, 0;\n";
    code += page_of(op, "%hwx_pg", shift_) + count_access(op, "%hwx_pg") +
            "sub.u32 %hwx_d, %hwx_pg, %hbfsim_w_p" + k + ";\n"
            "setp.gt.u32 %hwx_c, %hwx_d, %hbfsim_w_d" + k + ";\n";
    if (options_.native) {
        // Of a page in HBM, %hbfsim_w_p names the part that the copy read last (native_parts()), which is no page's number.
        code += ".reg .b32 %hwx_pt;\n"
                "add.s64 %hwx_t, " + op.base_register + ", " + text(op.offset) + ";\n"
                "shr.u64 %hwx_t, %hwx_t, " + text(fs::kNativePartShift) + ";\n"
                "cvt.u32.u64 %hwx_pt, %hwx_t;\n"
                "and.b32 %hwx_pt, %hwx_pt, " + text(fs::kNativeParts - 1) + ";\n" + native_part("%hwx_d", "%hwx_pg", "%hwx_pt") +
                "setp.ne.and.u32 %hwx_c, %hwx_d, %hbfsim_w_p" + k + ", %hwx_c;\n";
    }
    code += "setp.lt.and.u32 %hwx_c, %hwx_pg, %hbfsim_w_pages, %hwx_c;\n" + guard(op, "%hwx_c");
    // A copy of 0 bytes fills with zeros and reads nothing.
    if (op.source_size.starts_with("%")) code += "setp.ne.and.u32 %hwx_c, " + op.source_size + ", 0, %hwx_c;\n";
    if (op.source_size == "0") code += "setp.ne.u32 %hwx_c, 0, 0;\n";
    // follow() sets %hbfsim_w_d at the commit; until then it holds the part.
    if (options_.native) code += "@%hwx_c mov.u32 %hbfsim_w_d" + k + ", %hwx_pt;\n";
    code += "@%hwx_c mov.u32 %hbfsim_w_p" + k + ", %hwx_pg;\n"
            "@%hwx_c or.b32 %hbfsim_w_m, %hbfsim_w_m, " + text(1U << slot_) + ";\n}\n";
    const bool first = slot_++ == 0 && (!in_loop || !plan_.copies_before_loops) && !options_.by_page();
    // The request's time is that of the native copy: read it before the
    // bookkeeping, whose first run also waits for the instruction cache.
    return body((first ? "{\n.reg .b64 %hwx_t1;\nmov.u64 %hwx_t1, %globaltimer;\n" : "") + code +
                    (first ? first_copy(op) + "}\n" : std::string{}), text(id)) + native + "\n";
}

// The pages of a block reach the pool together: its first copies follow each
// other within 0.1 us, while hundreds of blocks start. So the warp takes the
// turn of its first new pages with the group's first copy, before other blocks
// get in between, counting as many new pages for each later copy as for this
// one. The commit corrects the count, too late for the blocks that have queued
// behind it: with pages in HBM in between (WaitView::early_turn 0) no turn is
// taken here. Later groups take their turn at the commit, and
// a loop behind such copies, as Triton's pipelines have, is left without this.
//
// A page at the border of two warps' rows is counted by one of them: by the
// warp that reads the first row in it, i.e. whose lowest address in the page
// is less than one row (the largest step between neighbouring lanes) behind
// the page's start.
std::string Emitter::first_copy(const PtxMemoryOp& op) const
{
    return "{\n.reg .b64 %hwx_x, %hwx_y, %hwx_a;\n.reg .b32 %hwx_u, %hwx_w, %hwx_am, %hwx_lt;\n.reg .pred %hwx_p, %hwx_h;\n"
           "setp.ne.u32 %hwx_p, %hbfsim_w_f, 0;\n"
           "@!%hwx_p bra $L__hbfsim_wn_@n@;\n"
           "setp.ne.u32 %hwx_h, %hbfsim_w_m, 0;\n"
           "activemask.b32 %hwx_am;\n"
           "vote.sync.any.pred %hwx_p, %hwx_h, %hwx_am;\n"
           "@!%hwx_p bra $L__hbfsim_wn_@n@;\n"
           "mov.u32 %hwx_lt, %lanemask_lt;\n"
           "selp.b32 %hwx_u, %hbfsim_w_p0, -1, %hwx_h;\n"
           "match.any.sync.b32 %hwx_w, %hwx_u, %hwx_am;\n"
           "and.b32 %hwx_w, %hwx_w, %hwx_lt;\n"
           "setp.eq.and.u32 %hwx_h, %hwx_w, 0, %hwx_h;\n"
           "cvt.u32.u64 %hwx_w, " + op.base_register + ";\n"
           "add.u32 %hwx_w, %hwx_w, " + text(op.offset) + ";\n"
           "shfl.sync.up.b32 %hwx_u|%hwx_p, %hwx_w, 1, 0, %hwx_am;\n"
           "sub.u32 %hwx_u, %hwx_w, %hwx_u;\n"
           "@!%hwx_p mov.u32 %hwx_u, 0;\n"
           "redux.sync.max.u32 %hwx_u, %hwx_u, %hwx_am;\n"
           "and.b32 %hwx_w, %hwx_w, " + text((1U << shift_) - 1) + ";\n"
           "setp.lt.and.u32 %hwx_h, %hwx_w, %hwx_u, %hwx_h;\n"
           "vote.sync.ballot.b32 %hwx_w, %hwx_h, %hwx_am;\n"
           "popc.b32 %hwx_w, %hwx_w;\n"
           "mul.lo.u32 %hbfsim_w_n, %hwx_w, " + text(plan_.copies) + ";\n"
           "setp.eq.u32 %hwx_p, %hwx_w, 0;\n"
           "@%hwx_p bra $L__hbfsim_wn_@n@;\n" +
           view("u64", "%hwx_a", offsetof(fs::WaitView, area)) +
           "mov.u64 %hwx_y, %hwx_t1;\n" + turn("%hbfsim_w_n", "%hbfsim_w_b", "%hbfsim_w_c") +
           "$L__hbfsim_wn_@n@:\n}\n";
}

// Finishes the claims of a group, once all its atomics are issued: turns in
// the queue, ready times, the group's deadline in %hwx_nd (0: none).
// start: when the warp first read the pages (ns); behind a load, %hwx_now has it
// in ready units and start is worked out when the queue needs it. copies: the
// sites are those of a commit group. %hwx_ex adds up how long bookkeeping that runs without
// waits, too, has blocked the warp (see the header).
std::string Emitter::claim(const std::vector<Site>& sites, const std::string& start, bool copies,
                           const std::set<std::size_t>& apart)
{
    const auto lo = [](std::size_t k) { return "%hwx_lo" + text(k); };
    const auto hi = [](std::size_t k) { return "%hwx_hi" + text(k); };
    const auto mine = [](std::size_t k) { return "%hwx_my" + text(k); };
    const auto count = text(sites.size());
    std::string code = ".reg .b32 %hwx_lo<" + count + ">, %hwx_hi<" + count + ">;\n"
                       ".reg .pred %hwx_my<" + count + ">, %hwx_tb;\n"
                       ".reg .b32 %hwx_cnt, %hwx_r, %hwx_rk, %hwx_svc;\n"
                       ".reg .b32 %hwx_bl;\n.reg .b64 %hwx_sl;\n"
                       "mov.u32 %hwx_cnt, 0;\n"
                       "mov.u32 %hwx_ex, 0;\n" +
                       (copies ? "shr.u64 %hwx_x, " + start + ", " + text(fs::kReadyUnitShift) + ";\n"
                                 "cvt.u32.u64 %hwx_now, %hwx_x;\n"
                               : std::string{});
    for (std::size_t k = 0; k < sites.size(); ++k) {
        // An older epoch in the state: this lane claimed the page. A newer one
        // (a later launch overlaps this one, or the counter wrapped) is
        // replaced, by the first warp that sees it: a plain exchange by the
        // second would take back the ready time the first has written.
        code += "mov.b64 {" + lo(k) + ", " + hi(k) + "}, " + sites[k].state + ";\n"
                "setp.gt.u32 %hwx_p, " + hi(k) + ", %hwx_ep;\n"
                "setp.ne.and.u32 %hwx_p, " + hi(k) + ", -1, %hwx_p;\n"
                "mov.b64 %hwx_y, {%hwx_id, %hwx_ep};\n"
                "mad.wide.u32 %hwx_x, " + sites[k].page + ", 8, %hwx_s;\n"
                "@%hwx_p atom.relaxed.gpu.global.cas.b64 " + sites[k].state + ", [%hwx_x], " + sites[k].state + ", %hwx_y;\n"
                "@%hwx_p mov.b64 {" + lo(k) + ", " + hi(k) + "}, " + sites[k].state + ";\n"
                "setp.ne.u32 " + mine(k) + ", " + hi(k) + ", %hwx_ep;\n"
                "setp.ne.and.u32 " + mine(k) + ", " + hi(k) + ", -1, " + mine(k) + ";\n"
                "vote.sync.ballot.b32 %hwx_u, " + mine(k) + ", %hwx_am;\n"
                "popc.b32 %hwx_u, %hwx_u;\n"
                "add.u32 %hwx_cnt, %hwx_cnt, %hwx_u;\n";
    }
    if (!copies && !options_.by_page()) {
        code += "setp.eq.u32 %hwx_p, %hwx_cnt, 0;\n"
                "@%hwx_p bra $L__hbfsim_wza_@n@;\n" + account({"%hwx_cnt"}) + "$L__hbfsim_wza_@n@:\n";
    }
    if (!copies && !data_.empty()) {
        // The claims returned; the data was there at %hwx_de.
        code += skip_if_zero("$L__hbfsim_wzb_@n@") + clock_after("%hwx_bl", "setp.eq.u32 %hwx_p, %hwx_cnt, 255;\n", "%hwx_de", "wzc") +
                "sub.u32 %hwx_ex, %hwx_bl, %hwx_de;\n"
                "$L__hbfsim_wzb_@n@:\n";
    }
    const bool early = copies && !options_.by_page();  // first_copy() took a turn
    code += early ? "redux.sync.max.u32 %hbfsim_w_n, %hbfsim_w_n, %hwx_am;\n"
                    "or.b32 %hwx_u, %hwx_cnt, %hbfsim_w_n;\n"
                  : "mov.u32 %hwx_u, %hwx_cnt;\n";
    code += "setp.eq.u32 %hwx_p, %hwx_u, 0;\n"
            "@%hwx_p bra $L__hbfsim_wk_@n@;\n";
    // From here to the label below only for new pages.
    const auto frequent = std::exchange(code, "$L__hbfsim_wrp_@n@:\n");
    if (options_.by_page()) {
        code += clock("%hwx_bl");
    } else if (!copies) {
        code += skip_if_zero("$L__hbfsim_wze_@n@");
    }
    const auto [away, back] = keep();
    // A latency provider with classes: the selector of its table.
    code += away + view("u32", "%hwx_u", offsetof(fs::WaitView, table)) +
            "setp.ne.u32 %hwx_tb, %hwx_u, 0;\n"
            "mov.u64 %hwx_sl, 0;\n"
            "@%hwx_tb ld.relaxed.gpu.global.u64 %hwx_sl, [%hwx_a+" + text(offsetof(fs::Area, latency)) + "];\n";
    if (options_.by_page()) {
        code += page_by_page(sites, start, !copies) +
                clock_after("%hwx_u", "setp.eq.u32 %hwx_p, " + std::string(options_.cache ? "%hwx_htn" : "%hwx_msn") + ", 255;\n",
                            "%hwx_bl", "wzg") +
                "sub.u32 %hwx_u, %hwx_u, %hwx_bl;\n"
                "add.u32 %hwx_ex, %hwx_ex, %hwx_u;\n";
    } else {
        code += (copies ? std::string{} : issue_time()) + turn_and_ready(sites, start, copies);
    }
    code = frequent + rarely(code + back) + "$L__hbfsim_wk_@n@:\n" + (copies ? std::string{} : skip_if_zero("$L__hbfsim_wze_@n@")) +
            "mov.u32 %hwx_r, 0;\n";
    for (std::size_t k = 0; k < sites.size(); ++k) {
        const auto spin = "$L__hbfsim_wp_@n@_" + text(k), known = "$L__hbfsim_wr_@n@_" + text(k);
        // Another warp claimed the page and is still taking its turn.
        code += "setp.eq.u32 %hwx_h, " + hi(k) + ", %hwx_ep;\n"
                "setp.ge.and.s32 %hwx_p, " + lo(k) + ", 0, %hwx_h;\n"
                "setp.ne.and.u32 %hwx_p, " + lo(k) + ", %hwx_id, %hwx_p;\n" +
                "mad.wide.u32 %hwx_x, " + sites[k].page + ", 8, %hwx_s;\n" + spin + ":\n"
                // The warp's lanes loop together. ptxas lets lanes that wait at
                // the end of a loop go on without the others (YIELD); the
                // collective operations below would then wait for lanes that
                // have left, for ever.
                "vote.sync.any.pred %hwx_c, %hwx_p, %hwx_am;\n"
                "@!%hwx_c bra " + known + ";\n"
                "@%hwx_p ld.relaxed.gpu.global.u32 " + lo(k) + ", [%hwx_x];\n"
                "@%hwx_p setp.ge.s32 %hwx_p, " + lo(k) + ", 0;\n"
                "bra " + spin + ";\n" + known + ":\n"
                "sub.u32 %hwx_u, " + lo(k) + ", %hwx_now;\n"
                "shl.b32 %hwx_u, %hwx_u, 1;\n"
                "shr.s32 %hwx_u, %hwx_u, 1;\n"
                "setp.lt.and.s32 %hwx_p, " + lo(k) + ", 0, %hwx_h;\n";
        if (!apart.contains(k)) {
            code += "@%hwx_p max.s32 %hwx_r, %hwx_r, %hwx_u;\n";
            continue;
        }
        // Its page number is not needed any more.
        code += "mov.u32 %hwx_w, 0;\n"
                "@%hwx_p max.s32 %hwx_w, %hwx_w, %hwx_u;\n"
                "redux.sync.max.s32 %hwx_w, %hwx_w, %hwx_am;\n"
                "setp.gt.s32 %hwx_p, %hwx_w, 0;\n"
                "add.u32 %hwx_u, %hwx_now, %hwx_w;\n"
                "or.b32 %hwx_u, %hwx_u, " + text(fs::kReadyFlag) + ";\n"
                "selp.b32 " + sites[k].page + ", %hwx_u, 0, %hwx_p;\n";
    }
    std::vector<std::string> pages;
    for (const auto k : apart) pages.push_back(sites[k].page);
    const bool exposed = options_.exposed_copies && copies && !options_.by_page();
    if (exposed) code += "// bookkeeping of the group\n" + clock("%hwx_ex") + "sub.u32 %hwx_ex, %hwx_ex, %hwx_now;\n";
    code += deadline(options_.by_page() || !copies || exposed, pages) + (copies ? "" : "$L__hbfsim_wze_@n@:\n");
    // A run without waits left the claims out.
    for (const auto& page : pages) code += "@%hwx_zr mov.u32 " + page + ", 0;\n";
    return code;
}

// %hwx_nd = the deadline %hwx_r ready units after %hwx_now (0 or less: none).
// The warp's lanes go on together: they share the latest ready time.
// blocked: the warp's deadlines move by %hwx_ex (see the header). also: more
// registers with deadlines.
std::string Emitter::deadline(bool blocked, const std::vector<std::string>& also) const
{
    std::string code = "redux.sync.max.s32 %hwx_r, %hwx_r, %hwx_am;\n" +
                       view("u32", "%hwx_u", offsetof(fs::WaitView, zero_injected)) +
                       "setp.ne.u32 %hwx_p, %hwx_u, 0;\n"
                       "@%hwx_p mov.u32 %hwx_r, 0;\n"
                       "add.u32 %hwx_u, %hwx_now, %hwx_r;\n"
                       "or.b32 %hwx_u, %hwx_u, " + text(fs::kReadyFlag) + ";\n"
                       "setp.gt.s32 %hwx_p, %hwx_r, 0;\n"
                       "@%hwx_p mov.u32 %hwx_nd, %hwx_u;\n";
    if (!blocked) return code;
    std::vector<std::string> open{"%hwx_nd"};
    for (std::uint32_t i = 0; i < plan_.depth; ++i) open.push_back(queue(i));
    if (plan_.split) open.push_back("%hbfsim_w_o");
    open.insert(open.end(), also.begin(), also.end());
    // Where the region of a held load had nothing to wait for, its register is
    // not a deadline and wait_held() does not look at it.
    for (const auto& held : held_) open.push_back(held.deadline);
    if (carries()) open.push_back("%hbfsim_w_k");
    for (const auto& deadline : open) {
        code += "setp.ne.u32 %hwx_p, " + deadline + ", 0;\n"
                "add.u32 %hwx_u, " + deadline + ", %hwx_ex;\n"
                "or.b32 %hwx_u, %hwx_u, " + text(fs::kReadyFlag) + ";\n"
                "@%hwx_p mov.u32 " + deadline + ", %hwx_u;\n";
    }
    return code;
}

// Counters of this SM (fast_settle::Area::wait_pages): one lane adds the
// warp's numbers. 'counts': registers, by kWaitCount*.
std::string Emitter::account(const std::vector<std::string>& counts) const
{
    std::string code = "mov.u32 %hwx_u, %smid;\n"
                       "and.b32 %hwx_u, %hwx_u, " + text(fs::kWaitSms - 1) + ";\n"
                       "mad.wide.u32 %hwx_y, %hwx_u, " + text(sizeof(fs::Area::wait_pages[0])) + ", %hwx_a;\n"
                       "and.b32 %hwx_u, %hwx_am, %hwx_lt;\n"
                       "setp.eq.u32 %hwx_p, %hwx_u, 0;\n";
    for (std::size_t i = 0; i < counts.size(); ++i) {
        code += "cvt.u64.u32 %hwx_x, " + counts[i] + ";\n"
                "@%hwx_p red.relaxed.gpu.global.add.u64 [%hwx_y+" +
                    text(offsetof(fs::Area, wait_pages) + 8 * i) + "], %hwx_x;\n";
        if (options_.shared_link && i == fs::kWaitCountPages) {
            code += "@%hwx_p add.u32 %hbfsim_w_pn, %hbfsim_w_pn, " + counts[i] + ";\n";
        }
        if (count_ && i == fs::kWaitCountPages) {
            code += "{\n.reg .b64 %hwx_v;\n" + by_sm("%hwx_v") + "@%hwx_p red.relaxed.gpu.global.add.u64 [%hwx_v+" +
                    text(offsetof(fs::AccessBySm, requests)) + "], %hwx_x;\n}\n";
        }
    }
    return code;
}

// Statements around the claim of new pages that put registers of the kernel into
// local memory and take them back. The claim needs registers of its own. In a
// kernel that uses nearly all it may have, ptxas makes room by keeping some of the
// kernel's values in memory all the time, and its inner loops read them back in
// every pass: at 640 threads per SM they no longer fit into the L1 cache
// (fused_moe, 4,096 tokens: 4 times the native time). Kept here, they leave the
// registers only while a warp claims new pages. Which registers are chosen
// changes the cost, not the result. First those that are needed last. The two
// addresses are equal, which ptxas must not find out: it would hand the value on
// in a register.
std::pair<std::string, std::string> Emitter::keep() const
{
    if (options_.keep == 0) return {};
    std::vector<std::pair<std::size_t, const Plan::Register*>> live;
    for (const auto& r : plan_.registers) {
        if (r.from >= line_ || r.to <= line_) continue;
        const auto next = std::lower_bound(r.lines.begin(), r.lines.end(), line_);
        live.emplace_back(next == r.lines.end() ? line_ : *next - line_, &r);
    }
    std::stable_sort(live.begin(), live.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    const auto base = [](std::size_t zero) {
        return "{\n.reg .b64 %hwx_kb, %hwx_kz;\n.reg .b32 %hwx_ku;\n" + view("u32", "%hwx_ku", zero) +
               "mov.u64 %hwx_kb, __hbfsim_kept;\ncvt.u64.u32 %hwx_kz, %hwx_ku;\nadd.s64 %hwx_kb, %hwx_kb, %hwx_kz;\n";
    };
    std::string away = base(offsetof(fs::WaitView, reserved0)), back = base(offsetof(fs::WaitView, reserved1));
    std::uint32_t at = 0;
    for (const std::uint32_t bytes : {8U, 4U}) {
        for (const auto& [distance, r] : live) {
            if (r->bytes != bytes || at + bytes > options_.keep) continue;
            const auto type = "." + std::string(bytes == 8 ? "b64" : "b32"), slot = "[%hwx_kb+" + text(at) + "]";
            away += "st.local" + type + " " + slot + ", " + r->name + ";\n";
            back += "ld.local" + type + " " + r->name + ", " + slot + ";\n";
            at += bytes;
        }
    }
    return {away + "}\n", back + "}\n"};
}

// %hwx_w = the queue's word for a page, before WaitView::word_mask.
std::string Emitter::page_word(const std::string& page) const
{
    return "shr.u32 %hwx_w, " + page + ", " + text(std::countr_zero(fs::kWaitChannels)) + ";\n"
           "add.u32 %hwx_w, %hwx_w, " + page + ";\n";
}

// Banks: fast_settle::page_ready() for the new pages of a group (%hwx_my<k>, or
// %hwx_ms<k> if the claims go page by page). The bank and the pool are asked at
// the same time, so a page that turns out to wait for its bank has a slot of the
// pool's queue; return_turns() gives it back.

// [%hwx_x] = the queue of site k's bank, %hwx_u = WaitView::bank_mask.
std::string Emitter::bank_address(const Site& site) const
{
    // The bank of a page is its number in the file, if the claim has it.
    return (options_.directory() ? "shr.u64 %hwx_x, " + site.word + ", " + text(arch::kDirectoryPageShift) + ";\n"
                                   "cvt.u32.u64 %hwx_w, %hwx_x;\n"
                                 : "mov.u32 %hwx_w, " + site.page + ";\n") +
           view("u32", "%hwx_u", offsetof(fs::WaitView, bank_mask)) +
           "and.b32 %hwx_w, %hwx_w, %hwx_u;\n"
           "mad.wide.u32 %hwx_x, %hwx_w, 8, %hwx_a;\n";
}

// Turns at the banks for the sites 'from' to from + kBankSites - 1, a few at a
// time, which bounds the registers. Left for bank_ready(): when the read begins
// (%hwx_bq<i>).
std::string Emitter::bank_requests(const std::vector<Site>& sites, std::size_t from, const std::string& start) const
{
    if (!options_.banks) return {};
    const auto word = "[%hwx_x+" + text(offsetof(fs::Area, bank_tail)) + "]";
    std::string code = from != 0 ? std::string{}
                                 : ".reg .b64 %hwx_bq<" + text(kBankSites) + ">;\n"
                                   ".reg .b64 %hwx_covered_ptr, %hwx_cover_ns;\n"
                                   ".reg .b32 %hwx_qword, %hwx_cover, %hwx_stack;\n"
                                   ".reg .b32 %hwx_bw, %hwx_ra;\n.reg .b64 %hwx_ya;\nmov.b32 %hwx_bw, 0;\n";
    for (auto k = from; k < std::min(from + kBankSites, sites.size()); ++k) {
        const auto i = text(k - from);
        code += service(sites[k].page, "$L__hbfsim_wbs_@n@_" + text(k)) +
                view("s32", "%hwx_u", offsetof(fs::WaitView, bank_hold)) +
                "cvt.s64.s32 %hwx_x, %hwx_u;\n"
                "mul.wide.u32 %hwx_y, %hwx_svc, " + text(kUnit) + ";\n"
                "add.s64 %hwx_y, %hwx_y, %hwx_x;\n" + view("u32", "%hwx_u", offsetof(fs::WaitView, take)) +
                "setp.eq.u32 %hwx_p, %hwx_u, 0;\n"
                "@%hwx_p mov.b64 %hwx_y, 0;\n" + bank_address(sites[k]) +
                "setp.ne.and.u32 %hwx_p, %hwx_u, 0, " + requested(k) + ";\n"
                "shl.b64 %hwx_bq" + i + ", " + start + ", " + text(fs::kWaitQueueShift) + ";\n"
                "@%hwx_p red.relaxed.gpu.global.max.u64 " + word + ", %hwx_bq" + i + ";\n"
                "@%hwx_p atom.relaxed.gpu.global.add.u64 %hwx_bq" + i + ", " + word + ", %hwx_y;\n";
    }
    return code;
}

// %hwx_rk: the ready time of site k's page from the pool's queue, on return with
// its bank. %hwx_svc: the page's service time. %hwx_bw counts the warp's pages that wait for a bank.
std::string Emitter::bank_ready(const std::vector<Site>& sites, std::size_t k, const std::string& start) const
{
    if (!options_.banks) return {};
    const auto i = text(k % kBankSites);
    return "shl.b64 %hwx_y, " + start + ", " + text(fs::kWaitQueueShift) + ";\n"
           "setp.gt.u64 %hwx_h, %hwx_bq" + i + ", %hwx_y;\n" + view("u32", "%hwx_u", offsetof(fs::WaitView, bank_leave)) +
           "cvt.u64.u32 %hwx_x, %hwx_u;\n"
           "add.s64 %hwx_x, %hwx_x, %hwx_bq" + i + ";\n"
           "add.s64 %hwx_x, %hwx_x, " + text(kUnit - 1) + ";\n"
           "shr.u64 %hwx_x, %hwx_x, " + text(fs::kReadyUnitShift + fs::kWaitQueueShift) + ";\n"
           "cvt.u32.u64 %hwx_u, %hwx_x;\n"
           "add.u32 %hwx_u, %hwx_u, %hwx_svc;\n"
           // Not before the pool could have moved all pages up to this one.
           "add.u32 %hwx_w, %hwx_ra, %hwx_svc;\n"
           "{\n.reg .b32 %hwx_tk;\n"
           "sub.u32 %hwx_tk, %hwx_w, %hwx_u;\n"
           "shl.b32 %hwx_tk, %hwx_tk, 1;\n"
           "setp.gt.s32 %hwx_p, %hwx_tk, 0;\n"
           "@%hwx_p mov.u32 %hwx_u, %hwx_w;\n"
           // An independent page may pass a waiting page only while that
           // earlier deadline covers this group's aggregate transfer.
           "sub.u32 %hwx_tk, %hwx_w, %hwx_cover;\n"
           "shl.b32 %hwx_tk, %hwx_tk, 1;\n"
           "setp.gt.or.s32 %hwx_p, %hwx_tk, 0, %hwx_h;\n"
           "selp.b32 %hwx_u, %hwx_u, %hwx_w, %hwx_h;\n" +
           // Discard a waiting page's provisional pool position. Its stack
           // reservation, if any, is final even for an out-of-order bank.
           (options_.stacks ? "@%hwx_h add.u32 %hwx_rk, %hwx_stack, %hwx_svc;\n"
                            : "@%hwx_h mov.u32 %hwx_rk, %hwx_w;\n") +
           "sub.u32 %hwx_tk, %hwx_u, %hwx_rk;\n"
           "shl.b32 %hwx_tk, %hwx_tk, 1;\n"
           "setp.gt.and.s32 %hwx_p, %hwx_tk, 0, %hwx_p;\n"
           "@%hwx_p mov.u32 %hwx_rk, %hwx_u;\n}\n"
           "vote.sync.ballot.b32 %hwx_u, %hwx_h, %hwx_am;\n"
           "popc.b32 %hwx_u, %hwx_u;\n"
           "add.u32 %hwx_bw, %hwx_bw, %hwx_u;\n" +
           // A page that did not wait keeps its bank until it has left the pool.
           "sub.u32 %hwx_u, %hwx_rk, %hwx_now;\n"
           "mul.wide.u32 %hwx_x, %hwx_u, " + text(kUnit) + ";\n"
           "add.s64 %hwx_y, %hwx_y, %hwx_x;\n" +
           // Publish an absolute time in ns, without the bank's hold time.
           // Only requested lanes can have acquired a nonzero bank wait.
           view("u32", "%hwx_u", offsetof(fs::WaitView, take)) +
           "setp.ne.and.u32 %hwx_p, %hwx_u, 0, %hwx_h;\n"
           "shr.u64 %hwx_x, %hwx_y, " + text(fs::kWaitQueueShift) + ";\n"
           "and.b64 %hwx_x, %hwx_x, -8;\n"
           "@%hwx_p red.release.gpu.global.max.u64 [%hwx_covered_ptr], %hwx_x;\n" +
           view("s32", "%hwx_u", offsetof(fs::WaitView, bank_hold)) +
           "cvt.s64.s32 %hwx_x, %hwx_u;\n"
           "add.s64 %hwx_y, %hwx_y, %hwx_x;\n" + bank_address(sites[k]) +
           "setp.ne.and.u32 %hwx_p, %hwx_u, 0, " + requested(k) + ";\n"
           "not.pred %hwx_h, %hwx_h;\n"
           "and.pred %hwx_p, %hwx_p, %hwx_h;\n" + view("u32", "%hwx_u", offsetof(fs::WaitView, take)) +
           "setp.ne.and.u32 %hwx_p, %hwx_u, 0, %hwx_p;\n"
           "@%hwx_p red.relaxed.gpu.global.max.u64 [%hwx_x+" + text(offsetof(fs::Area, bank_tail)) + "], %hwx_y;\n";
}

// The group's turn among all pages (Area::all_queue), for claims whose turn in the
// pool's queue may have been taken earlier (elsewhere next_turn() takes both at
// once): its request goes out with those of the banks and the pool, %hwx_ya.
// all_turn_end(), behind turn_end():
// %hwx_ra = its end.
std::string Emitter::all_turn(const std::vector<Site>& sites, const std::string& pages, const std::string& start) const
{
    if (!options_.banks) return {};
    return "mov.u64 %hwx_y, " + start + ";\n" + (counts_words() ? std::string{} : page_word(sites[0].page)) +
           turn(pages, "%hwx_ya", counts_words() ? "%hbfsim_w_c" : "%hwx_w", offsetof(fs::Area, all_queue));
}
std::string Emitter::all_turn_end(const std::string& pages, const std::string& start) const
{
    if (!options_.banks) return {};
    return "mov.u32 %hwx_ra, %hwx_r;\nmov.b64 %hwx_y, %hwx_ya;\n" + turn_end(pages, start) +
           "{\n.reg .b32 %hwx_tk;\nmov.u32 %hwx_tk, %hwx_r;\nmov.u32 %hwx_r, %hwx_ra;\nmov.u32 %hwx_ra, %hwx_tk;\n}\n";
}

// Behind all of the group's pages: the slots of those that wait for a bank go
// back to the word they came from.
std::string Emitter::return_turns(const std::vector<Site>& sites) const
{
    if (!options_.banks) return {};
    return (counts_words() ? std::string{"sub.u32 %hwx_w, %hbfsim_w_c, 5;\n"} : page_word(sites[0].page)) +
           view("u32", "%hwx_u", offsetof(fs::WaitView, word_mask)) +
           "and.b32 %hwx_w, %hwx_w, %hwx_u;\n"
           "mad.wide.u32 %hwx_x, %hwx_w, " + text(sizeof(fs::Area::wait_queue[0])) + ", %hwx_a;\n" +
           view("u32", "%hwx_u", offsetof(fs::WaitView, turn)) + view("u32", "%hwx_w", offsetof(fs::WaitView, take)) +
           "and.b32 %hwx_u, %hwx_u, %hwx_w;\n"
           "mul.wide.u32 %hwx_y, %hwx_bw, %hwx_u;\n"
           "neg.s64 %hwx_y, %hwx_y;\n"
           "and.b32 %hwx_u, %hwx_am, %hwx_lt;\n"
           "setp.eq.u32 %hwx_h, %hwx_u, 0;\n"
           "setp.ne.and.u64 %hwx_p, %hwx_y, 0, %hwx_h;\n"
           "@%hwx_p red.relaxed.gpu.global.add.u64 [%hwx_x+" + text(offsetof(fs::Area, wait_queue)) + "], %hwx_y;\n";
}

// The turn of a group's new pages. A kernel with copies counts its warps' turns
// in %hbfsim_w_c, so that they use the words equally even if there are few
// pages, and so does one that reads rows of a matrix (Plan::rows): the first
// pages of its groups are a fixed number of pages apart. Other kernels save the
// register and take the word by the page: every page has one turn per launch.
// all: where the turn among all pages goes (see all_turn()), or empty.
std::string Emitter::next_turn(const std::vector<Site>& sites, const std::string& pages, const std::string& start,
                               const std::string& all) const
{
    const std::string at = "mov.u64 %hwx_y, " + start + ";\n";
    constexpr auto queue = offsetof(fs::Area, wait_queue);
    if (counts_words()) return at + turn(pages, "%hwx_y", "%hbfsim_w_c", queue, all);
    return at + page_word(sites[0].page) + turn(pages, "%hwx_y", "%hwx_w", queue, all);
}

// The claims of a plain pool: one turn for all new pages of the group, ready
// together.
std::string Emitter::turn_and_ready(const std::vector<Site>& sites, const std::string& start, bool copies) const
{
    const auto lo = [](std::size_t k) { return "%hwx_lo" + text(k); };
    const auto hi = [](std::size_t k) { return "%hwx_hi" + text(k); };
    const auto mine = [](std::size_t k) { return "%hwx_my" + text(k); };
    std::string code = bank_requests(sites, 0, start) + all_turn(sites, "%hwx_cnt", start);
    // The new pages' turn in the queue. With a turn taken at the first copy,
    // only the difference to the pages counted there. Warps of one block race
    // for the pages between them, one gains what the other loses. The block's
    // differences go to one word, where they cancel; spread over the warps'
    // words they would load some more than others, and a pool with idle words
    // is slower than one queue.
    if (copies) {
        code += "setp.eq.u32 %hwx_p, %hbfsim_w_n, 0;\n"
                "@%hwx_p bra $L__hbfsim_wo_@n@;\n"
                "mov.u32 %hwx_u, %ctaid.x;\nmov.u32 %hwx_w, %ctaid.y;\nadd.u32 %hwx_u, %hwx_u, %hwx_w;\n" +
                view("u32", "%hwx_w", offsetof(fs::WaitView, word_mask)) +
                "and.b32 %hwx_u, %hwx_u, %hwx_w;\n"
                "mad.wide.u32 %hwx_x, %hwx_u, " + text(sizeof(fs::Area::wait_queue[0])) + ", %hwx_a;\n"
                "and.b32 %hwx_u, %hwx_am, %hwx_lt;\n"
                "setp.eq.u32 %hwx_h, %hwx_u, 0;\n" + view("u32", "%hwx_u", offsetof(fs::WaitView, turn)) +
                view("u32", "%hwx_w", offsetof(fs::WaitView, take)) +
                "and.b32 %hwx_u, %hwx_u, %hwx_w;\n"
                "sub.u32 %hwx_w, %hwx_cnt, %hbfsim_w_n;\n"
                "mul.wide.s32 %hwx_y, %hwx_w, %hwx_u;\n"
                "setp.ne.and.u32 %hwx_p, %hwx_w, 0, %hwx_h;\n"
                "@%hwx_p red.relaxed.gpu.global.add.u64 [%hwx_x+" + text(offsetof(fs::Area, wait_queue)) + "], %hwx_y;\n"
                "mov.b64 %hwx_y, %hbfsim_w_b;\n"
                "bra $L__hbfsim_wh_@n@;\n"
                "$L__hbfsim_wo_@n@:\n";
    }
    code += next_turn(sites, "%hwx_cnt", start) +
            "$L__hbfsim_wh_@n@:\n" +
            (counts_words() ? "add.u32 %hbfsim_w_c, %hbfsim_w_c, 5;\n" : "") +
            std::string(copies ? "mov.b32 %hbfsim_w_n, 0;\nmov.b32 %hbfsim_w_f, 0;\n" : "") +
            turn_end("%hwx_cnt", start) + all_turn_end("%hwx_cnt", start);
    for (std::size_t k = 0; k < sites.size(); ++k) {
        if (k != 0 && k % kBankSites == 0) code += bank_requests(sites, k, start);
        code += service(sites[k].page, "$L__hbfsim_wl_@n@_" + text(k)) +
                "add.u32 %hwx_rk, %hwx_r, %hwx_svc;\n" + bank_ready(sites, k, start) +
                "or.b32 %hwx_rk, %hwx_rk, " + text(fs::kReadyFlag) + ";\n"
                "@" + mine(k) + " mov.u32 " + lo(k) + ", %hwx_rk;\n"
                "@" + mine(k) + " mov.u32 " + hi(k) + ", %hwx_ep;\n"
                "mad.wide.u32 %hwx_x, " + sites[k].page + ", 8, %hwx_s;\n"
                "{\n.reg .b64 %hwx_z;\nmov.b64 %hwx_z, {%hwx_rk, %hwx_ep};\n"
                "@" + mine(k) + " st.relaxed.gpu.global.u64 [%hwx_x], %hwx_z;\n}\n";
    }
    code += return_turns(sites);
    return copies ? code + account({"%hwx_cnt"}) : code;
}

// Moves the group deadlines by one commit; %hwx_nd is the group's own.
std::string Emitter::shift()
{
    if (plan_.depth == 1) return later(queue(0), "%hwx_nd");
    std::string code = later(queue(plan_.depth - 1), queue(plan_.depth - 2));
    for (auto i = plan_.depth - 2; i > 0; --i) code += "mov.b32 " + queue(i) + ", " + queue(i - 1) + ";\n";
    return code + "mov.b32 " + queue(0) + ", %hwx_nd;\n";
}

// %hwx_c: %hwx_u is not 0, or a group from 'newest' on has a deadline, or
// (uncommitted) copies without a commit have one.
std::string Emitter::any_open(std::uint32_t newest, bool uncommitted)
{
    std::string code;
    for (auto i = newest; i < plan_.depth; ++i) code += "or.b32 %hwx_u, %hwx_u, " + queue(i) + ";\n";
    if (plan_.split && uncommitted) code += "or.b32 %hwx_u, %hwx_u, %hbfsim_w_o;\n";
    return code + "setp.ne.u32 %hwx_c, %hwx_u, 0;\n";
}

// Sleeps until %hwx_nd and adds the time to the launch's critical wait.
std::string Emitter::sleep()
{
    const auto totals = [](std::size_t field) { return "[%hwx_a+" + text(offsetof(fs::Area, totals) + field) + "]"; };
    const auto timing = [](std::size_t field) { return "[%hwx_st+" + text(field) + "]"; };
    const std::string again = "$L__hbfsim_ws_@n@", done = "$L__hbfsim_wd_@n@";
    std::string code = "$L__hbfsim_wrs_@n@:\n";
    // One lane keeps the account before the warp sleeps. The others go through
    // it too, with their predicates off: were they to sleep meanwhile, the
    // account could run after their sleep and prolong it. A rest shorter than
    // the account's own round trips is only added up.
    code += "activemask.b32 %hwx_am;\n"
            "redux.sync.max.u32 %hwx_w, %hwx_u, %hwx_am;\n"
            "shr.u32 %hwx_w, %hwx_w, 1;\n"
            "mov.u32 %hwx_lt, %lanemask_lt;\n"
            "and.b32 %hwx_lt, %hwx_lt, %hwx_am;\n"
            "setp.eq.u32 %hwx_c, %hwx_lt, 0;\n" +
            view("u64", "%hwx_a", offsetof(fs::WaitView, area)) +
            view("u64", "%hwx_st", offsetof(fs::WaitView, timing)) + epoch() +
            // the warp's slot in the machine, for the last launches (fast_settle::wait_slot)
            "mov.u32 %hwx_lt, %smid;\n"
            "shl.b32 %hwx_lt, %hwx_lt, 6;\n"
            "mov.u32 %hwx_u, %warpid;\n"
            "or.b32 %hwx_lt, %hwx_lt, %hwx_u;\n"
            "and.b32 %hwx_lt, %hwx_lt, " + text(fs::kWaitWarps - 1) + ";\n"
            "and.b32 %hwx_id, %hwx_ep, " + text(fs::kWaitLaunches / 2 - 1) + ";\n"
            "shr.u32 %hwx_u, %hwx_ep, 31;\n"
            "mad.lo.u32 %hwx_id, %hwx_u, " + text(fs::kWaitLaunches / 2) + ", %hwx_id;\n"
            "mad.lo.u32 %hwx_lt, %hwx_id, " + text(fs::kWaitWarps) + ", %hwx_lt;\n"
            "mad.wide.u32 %hwx_x, %hwx_lt, 8, %hwx_a;\n"
            "mov.b32 %hwx_u, 0;\n"
            "mov.b64 %hwx_y, {%hwx_u, %hwx_ep};\n"
            "@%hwx_c red.relaxed.gpu.global.max.u64 [%hwx_x+" + text(offsetof(fs::Area, wait_chain)) + "], %hwx_y;\n"
            "cvt.u64.u32 %hwx_y, %hwx_w;\n"
            "setp.lt.u32 %hwx_p, %hwx_w, " + text(2048U >> fs::kReadyUnitShift) + ";\n"
            "@!%hwx_p bra $L__hbfsim_wa_@n@;\n"
            "@%hwx_c red.relaxed.gpu.global.add.u64 [%hwx_x+" + text(offsetof(fs::Area, wait_chain)) + "], %hwx_y;\n"
            "bra " + again + ";\n"
            "$L__hbfsim_wa_@n@:\n"
            "@%hwx_c atom.relaxed.gpu.global.add.u64 %hwx_x, [%hwx_x+" + text(offsetof(fs::Area, wait_chain)) + "], %hwx_y;\n"
            // One word holds the launch's longest chain. Only a warp whose own
            // is longer writes to it: thousands of warps wait at the same time.
            "mad.wide.u32 %hwx_s, %hwx_id, 8, %hwx_a;\n"
            "mov.b64 %hwx_t0, 0;\n"
            "@%hwx_c ld.relaxed.gpu.global.u64 %hwx_t0, [%hwx_s+" + text(offsetof(fs::Area, wait_launch)) + "];\n"
            "add.s64 %hwx_x, %hwx_x, %hwx_y;\n"
            "cvt.u32.u64 %hwx_w, %hwx_x;\n"
            "mov.b64 {%hwx_u, %hwx_lt}, %hwx_t0;\n"
            "setp.eq.u32 %hwx_h, %hwx_lt, %hwx_ep;\n"
            "setp.le.and.u32 %hwx_h, %hwx_w, %hwx_u, %hwx_h;\n"
            "not.pred %hwx_h, %hwx_h;\n"
            "and.pred %hwx_c, %hwx_c, %hwx_h;\n"
            "mov.b64 %hwx_y, {%hwx_w, %hwx_ep};\n"
            "mov.b64 %hwx_x, %hwx_s;\n"
            "@%hwx_c atom.relaxed.gpu.global.max.u64 %hwx_y, [%hwx_x+" + text(offsetof(fs::Area, wait_launch)) + "], %hwx_y;\n"
            "mov.b64 {%hwx_u, %hwx_lt}, %hwx_y;\n"
            "setp.ne.and.u32 %hwx_h, %hwx_lt, %hwx_ep, %hwx_c;\n"
            "@%hwx_h mov.u32 %hwx_u, 0;\n"
            "setp.gt.and.u32 %hwx_c, %hwx_w, %hwx_u, %hwx_c;\n"
            // The launch's longest chain grew. The totals take the growth, so
            // that they hold the sum of the launches' maxima.
            "sub.u32 %hwx_w, %hwx_w, %hwx_u;\n"
            "mul.wide.u32 %hwx_x, %hwx_w, " + text(1U << fs::kReadyUnitShift) + ";\n"
            "mov.u64 %hwx_y, 1;\n"
            "@%hwx_h red.relaxed.gpu.global.add.u64 " + timing(offsetof(DeviceTimingState, wait_events)) + ", %hwx_y;\n";
    for (const auto field : {offsetof(fs::Totals, delay_ns), offsetof(fs::Totals, latency_ns),
                             offsetof(fs::Totals, realized_ns)}) {
        code += "@%hwx_c red.relaxed.gpu.global.add.u64 " + totals(field) + ", %hwx_x;\n";
    }
    for (const auto field : {offsetof(DeviceTimingState, charged_wait_ns), offsetof(DeviceTimingState, realized_wait_ns),
                             offsetof(DeviceTimingState, critical_wait_ns)}) {
        code += "@%hwx_c red.relaxed.gpu.global.add.u64 " + timing(field) + ", %hwx_x;\n";
    }
    // Only for warps that have to wait.
    return rest(done) +
           rarely(code + again + ":\n" + rest(done) +
                  // Half of what is left: a nanosleep may take twice its operand.
                  "shl.b32 %hwx_w, %hwx_u, " + text(fs::kReadyUnitShift - 2) + ";\n"
                  "min.u32 %hwx_w, %hwx_w, 20000;\n"
                  "setp.lt.u32 %hwx_p, %hwx_w, 64;\n"
                  "@%hwx_p bra " + again + ";\n"
                  "nanosleep.u32 %hwx_w;\n"
                  "bra " + again + ";\n") + done + ":\n";
}

std::string Emitter::claim_inputs() const
{
    return view("u64", "%hwx_a", offsetof(fs::WaitView, area)) +
           view("u64", "%hwx_s", offsetof(fs::WaitView, states)) +
           "mov.u32 %hwx_lt, %lanemask_lt;\n" + epoch() + kWarp;
}

// Memory that the L2 cache does not keep (Options::reads). Every load is a
// request for the bytes that the warp's lanes read from one 128-byte line; the
// lowest lane adds its cost to 'sum' (WaitView::read_cost). The page's state
// counts the bytes this launch has read from the page: blocks that read the
// same rows again slow the link down further (WaitView::read_repeat).
std::string Emitter::request(const PtxMemoryOp& op, const std::string& page, const std::string& sum) const
{
    const bool constant = op.source_size.empty() || !op.source_size.starts_with("%");
    const auto bytes = op.source_size.empty() ? text(op.bytes) : op.source_size;
    const auto table = [](const char* target, const std::string& index, std::size_t field) {
        return "mad.wide.u32 %hwx_x, " + index + ", 4, %hwx_vw;\n"
               "ld.const.u32 " + target + ", [%hwx_x+" + text(field) + "];\n";
    };
    return "{\n.reg .b64 %hwx_v, %hwx_vw;\n.reg .b32 %hwx_lo, %hwx_hi, %hwx_m, %hwx_b, %hwx_co, %hwx_f;\n"
           "mad.wide.u32 %hwx_x, " + page + ", 8, %hwx_s;\n"
           "mov.b32 %hwx_u, 0;\n"
           "mov.b64 %hwx_y, {%hwx_u, %hwx_ep};\n"
           "atom.relaxed.gpu.global.max.u64 %hwx_v, [%hwx_x], %hwx_y;\n"
           "mov.b64 {%hwx_lo, %hwx_hi}, %hwx_v;\n"
           // The state of a launch with a larger epoch (see claim()).
           "setp.gt.u32 %hwx_p, %hwx_hi, %hwx_ep;\n"
           "setp.ne.and.u32 %hwx_p, %hwx_hi, -1, %hwx_p;\n"
           "@%hwx_p atom.relaxed.gpu.global.cas.b64 %hwx_v, [%hwx_x], %hwx_v, %hwx_y;\n"
           "@%hwx_p mov.b64 {%hwx_lo, %hwx_hi}, %hwx_v;\n"
           // A page of the hull that no range covers is no request.
           "setp.ne.u32 %hwx_h, %hwx_hi, -1;\n"
           "mov.u64 %hbfsim_w_rt, %globaltimer;\n"
           "add.s64 %hwx_y, " + op.base_register + ", " + text(op.offset) + ";\n"
           "shr.u64 %hwx_y, %hwx_y, 7;\n"
           "cvt.u32.u64 %hwx_u, %hwx_y;\n"
           "selp.b32 %hwx_u, %hwx_u, -1, %hwx_h;\n"
           "match.any.sync.b32 %hwx_m, %hwx_u, %hwx_am;\n" +
           (constant ? "popc.b32 %hwx_b, %hwx_m;\nmul.lo.u32 %hwx_b, %hwx_b, " + bytes + ";\n"
                     : "redux.sync.add.u32 %hwx_b, " + bytes + ", %hwx_m;\n") +
           "and.b32 %hwx_u, %hwx_m, %hwx_lt;\n"
           "setp.eq.and.u32 %hwx_c, %hwx_u, 0, %hwx_h;\n"
           "mov.b32 %hwx_f, 0;\n"
           "@%hwx_c atom.relaxed.gpu.global.add.u32 %hwx_f, [%hwx_x], %hwx_b;\n"
           "shr.u32 %hwx_f, %hwx_f, " + text(shift_) + ";\n"
           "add.u32 %hwx_f, %hwx_f, 1;\n"
           "min.u32 %hwx_f, %hwx_f, 16;\n"
           "mov.u64 %hwx_vw, __hbfsim_wait_view;\n" + table("%hwx_f", "%hwx_f", offsetof(fs::WaitView, read_repeat)) +
           "shr.u32 %hwx_u, %hwx_b, 2;\n"
           "min.u32 %hwx_u, %hwx_u, 32;\n" + table("%hwx_co", "%hwx_u", offsetof(fs::WaitView, read_cost)) +
           "mul.lo.u32 %hwx_co, %hwx_co, %hwx_f;\n"
           "shr.u32 %hwx_co, %hwx_co, 8;\n"
           "@%hwx_c add.u32 " + sum + ", " + sum + ", %hwx_co;\n"
           "setp.ne.and.u32 %hwx_p, %hwx_hi, %hwx_ep, %hwx_h;\n"
           "vote.sync.ballot.b32 %hwx_u, %hwx_p, %hwx_am;\n"
           "popc.b32 %hwx_b, %hwx_u;\n" + account({"%hwx_b"}) + "}\n";
}

// The deadline of a group of such requests: their turn in the pool's queue and
// one service time. sum: what request() added up; start: their time.
std::string Emitter::served(const std::string& sum, const std::string& start, bool copies) const
{
    const auto word = "[%hwx_x+" + text(offsetof(fs::Area, wait_queue)) + "]";
    const std::string since = "mov.u64 %hwx_x, %globaltimer;\nsub.s64 %hwx_x, %hwx_x, %hbfsim_w_rt;\n"
                              "shr.u64 %hwx_x, %hwx_x, " + text(fs::kReadyUnitShift) + ";\ncvt.u32.u64 %hwx_ex, %hwx_x;\n";
    return ".reg .b64 %hwx_v, %hwx_q;\n.reg .b32 %hwx_r, %hwx_sh;\n" +
           // Taking the turn is hidden in the wait behind a load.
           (copies ? std::string{} : skip_if_zero("$L__hbfsim_wze_@n@") + since + issue_time()) +
           "redux.sync.add.u32 %hwx_w, " + sum + ", %hwx_am;\n" +
           view("u32", "%hwx_sh", offsetof(fs::WaitView, word_shift)) +
           "cvt.u64.u32 %hwx_v, %hwx_w;\n"
           "shl.b64 %hwx_v, %hwx_v, %hwx_sh;\n"
           "shr.u64 %hwx_v, %hwx_v, " + text(8 - fs::kWaitQueueShift) + ";\n" +
           view("u32", "%hwx_u", offsetof(fs::WaitView, word_mask)) +
           "and.b32 %hwx_u, %hbfsim_w_c, %hwx_u;\n"
           "add.u32 %hbfsim_w_c, %hbfsim_w_c, 5;\n"
           "mad.wide.u32 %hwx_x, %hwx_u, " + text(sizeof(fs::Area::wait_queue[0])) + ", %hwx_a;\n"
           "and.b32 %hwx_u, %hwx_am, %hwx_lt;\n"
           "setp.eq.u32 %hwx_h, %hwx_u, 0;\n"
           "shl.b64 %hwx_y, " + start + ", " + text(fs::kWaitQueueShift) + ";\n"
           "mov.b64 %hwx_q, %hwx_y;\n"
           "@%hwx_h red.relaxed.gpu.global.max.u64 " + word + ", %hwx_y;\n" +
           view("u32", "%hwx_u", offsetof(fs::WaitView, take)) +
           "setp.ne.u32 %hwx_p, %hwx_u, 0;\n"
           "selp.b64 %hwx_y, %hwx_v, 0, %hwx_p;\n"
           "@%hwx_h atom.relaxed.gpu.global.add.u64 %hwx_q, " + word + ", %hwx_y;\n"
           "shl.b64 %hwx_y, " + start + ", " + text(fs::kWaitQueueShift) + ";\n"
           "setp.gt.u64 %hwx_p, %hwx_q, %hwx_y;\n"
           "@!%hwx_p shr.u64 %hwx_v, %hwx_v, %hwx_sh;\n"
           "add.u64 %hwx_q, %hwx_q, %hwx_v;\n"
           "sub.u64 %hwx_q, %hwx_q, %hwx_y;\n"
           "shr.u64 %hwx_q, %hwx_q, " + text(fs::kWaitQueueShift + fs::kReadyUnitShift) + ";\n"
           "cvt.u32.u64 %hwx_r, %hwx_q;\n"
           "selp.b32 %hwx_r, %hwx_r, 0, %hwx_h;\n" + view("u32", "%hwx_u", offsetof(fs::WaitView, service)) +
           "add.u32 %hwx_r, %hwx_r, %hwx_u;\n"
           "setp.eq.u32 %hwx_p, %hwx_w, 0;\n"
           "@%hwx_p mov.b32 %hwx_r, 0;\n"
           "shr.u64 %hwx_x, " + start + ", " + text(fs::kReadyUnitShift) + ";\n"
           "cvt.u32.u64 %hwx_now, %hwx_x;\n" +
           (copies ? since : std::string{}) + deadline(true) + (copies ? "" : "$L__hbfsim_wze_@n@:\n");
}

std::string Emitter::read_copy(const PtxMemoryOp& op, const std::string& native, std::uint64_t id)
{
    std::string test = slot_ == 0 ? "mov.b32 %hbfsim_w_m, 0;\nmov.b32 %hbfsim_w_bt, 0;\n" : "";
    test += page_of(op, "%hbfsim_w_pg", shift_) + count_access(op, "%hbfsim_w_pg") +
            "setp.lt.u32 %hwx_c, %hbfsim_w_pg, %hbfsim_w_pages;\n" + guard(op, "%hwx_c");
    if (op.source_size.starts_with("%")) test += "setp.ne.and.u32 %hwx_c, " + op.source_size + ", 0, %hwx_c;\n";
    if (op.source_size == "0") test += "setp.ne.u32 %hwx_c, 0, 0;\n";
    ++slot_;
    return native + "\n" +
           body("{ // HBFSim FAST wait: copy @n@\n.reg .b64 %hwx_t;\n.reg .pred %hwx_c;\n", text(id)) +
           branch_out(test, "mov.b32 %hbfsim_w_m, 1;\nactivemask.b32 %hwx_am;\n" + claim_inputs() +
                                request(op, "%hbfsim_w_pg", "%hbfsim_w_bt"), id) +
           body("}\n$L__hbfsim_wb_@n@:\n", text(id));
}

// Code that runs only for new pages or open deadlines goes behind the kernel's
// last instruction: the path that every load takes stays short and straight,
// also for the instruction cache. test leaves its verdict in %hwx_c.
std::string Emitter::branch_out(const std::string& test, const std::string& code, std::uint64_t id)
{
    cold_ += body("$L__hbfsim_wx_@n@:\n{\n" + std::string(kScratch) + code + "}\nbra $L__hbfsim_wb_@n@;\n", text(id));
    return body(test + "@%hwx_c bra $L__hbfsim_wx_@n@;\n", text(id));
}

// Claims of the group's copies so far; their deadline is in %hwx_nd (0: none).
std::string Emitter::claims(std::uint32_t copies)
{
    std::string code = "mov.u32 %hwx_nd, 0;\n"
                       "setp.ne.u32 %hwx_h, %hbfsim_w_m, 0;\n"
                       "@!%hwx_h bra $L__hbfsim_wq_@n@;\n"
                       "activemask.b32 %hwx_am;\n"
                       "mov.u64 %hwx_t0, %globaltimer;\n" + claim_inputs();
    if (options_.reads) return code + served("%hbfsim_w_bt", "%hwx_t0", true) + "$L__hbfsim_wq_@n@:\n";
    code += ".reg .b64 %hwx_v<" + text(copies) + ">;\n" + (options_.native ? native_parts(copies) : std::string{});
    std::vector<Site> sites;
    for (std::uint32_t k = 0; k < copies; ++k) {
        sites.push_back({"%hbfsim_w_p" + text(k), "%hwx_v" + text(k), {}});
        code += "mov.b64 " + sites[k].state + ", -1;\n"
                "and.b32 %hwx_u, %hbfsim_w_m, " + text(1U << k) + ";\n"
                "setp.ne.u32 %hwx_h, %hwx_u, 0;\n" +
                (options_.native ? "@%hwx_cb" + text(k) + " setp.ne.u32 %hwx_h, 0, 0;\n" : std::string{}) +
                issue(sites[k].page, sites[k].state) + follow(k);
    }
    return code + claim(sites, "%hwx_t0", true) + (options_.native ? later("%hwx_nd", "%hwx_cp") : std::string{}) + "$L__hbfsim_wq_@n@:\n";
}

// Before the end of a basic block with copies whose commit follows in another
// one: the block may be skipped or run again. Their deadline waits in
// %hbfsim_w_o for the commit.
std::string Emitter::close_block(std::uint64_t id)
{
    if (slot_ == 0) return {};
    const auto copies = std::exchange(slot_, 0U);
    return body("{ // HBFSim FAST wait: open group @n@\n.reg .pred %hwx_c;\n", text(id)) +
           branch_out("setp.ne.u32 %hwx_c, %hbfsim_w_m, 0;\n", claims(copies) + later("%hbfsim_w_o", "%hwx_nd"), id) +
           body("}\n$L__hbfsim_wb_@n@:\n", text(id));
}

std::string Emitter::commit(const std::string& native, std::uint64_t id)
{
    if (plan_.depth == 0) return native + "\n";
    const auto copies = slot_;
    slot_ = 0;
    std::string code = copies != 0 ? claims(copies) : "mov.u32 %hwx_nd, 0;\n";
    if (plan_.split) code += later("%hwx_nd", "%hbfsim_w_o") + "mov.b32 %hbfsim_w_o, 0;\n";
    // Every group passes here, so the test is a branch of the lanes with new
    // pages, not a vote of the warp.
    return native + "\n" +
           body("{ // HBFSim FAST wait: commit @n@\n.reg .b32 %hwx_u;\n.reg .pred %hwx_c;\n", text(id)) +
           branch_out("mov.b32 %hwx_u, " + std::string(copies != 0 ? "%hbfsim_w_m" : "0") + ";\n" + any_open(0, true),
                      code + shift(), id) +
           body("}\n$L__hbfsim_wb_@n@:\n", text(id));
}

std::string Emitter::wait_group(const std::string& native, std::uint32_t newest, bool all, std::uint64_t id)
{
    if (plan_.depth == 0) return native.empty() ? native : native + "\n";
    if (all) newest = 0;
    std::string code = "mov.u32 %hwx_nd, 0;\n";
    for (auto i = newest; i < plan_.depth; ++i) {
        code += later("%hwx_nd", queue(i)) + "mov.b32 " + queue(i) + ", 0;\n";
    }
    if (all && plan_.split) code += later("%hwx_nd", "%hbfsim_w_o") + "mov.b32 %hbfsim_w_o, 0;\n";
    return body("{ // HBFSim FAST wait: use @n@\n.reg .b32 %hwx_u;\n.reg .pred %hwx_c;\n", text(id)) +
           branch_out("mov.b32 %hwx_u, 0;\n" + any_open(newest, all), code + sleep(), id) +
           body("}\n$L__hbfsim_wb_@n@:\n", text(id)) + (native.empty() ? "" : native + "\n");
}

std::string Emitter::load(const PtxMemoryOp& op, const std::string& native,
                          const std::vector<std::string>& destinations, bool in_loop, std::uint64_t id,
                          const Plan::Stream& stream, int destination_bits)
{
    const auto n = text(id);
    std::string out;
    if (stream.place == Plan::Stream::Inside && !options_.reads) {
        // Its page is the first or the last load's.
        loaded_.insert(destinations.begin(), destinations.end());
        run_registers_.insert(destinations.begin(), destinations.end());
        return native + "\n" +
               (count_ ? "{\n.reg .b64 %hwx_t;\n.reg .b32 %hwx_n;\n" + page_of(op, "%hwx_n", shift_) +
                             count_access(op, "%hwx_n") + "}\n"
                       : std::string{});
    }
    // The first and the last load of a run are settled together.
    if (region_sites_.size() + (stream.place == Plan::Stream::First ? 1 : 0) >= kMostLoads) out += settle_loads(id + 1'000'000'000ULL);
    if (region_sites_.empty()) {
        region_ = n;
        out += body(".reg .b32 %hwl_t@n@;\nmov.b32 %hwl_t@n@, 0;\n" +
                        std::string(options_.reads ? ".reg .b32 %hwl_b@n@;\nmov.b32 %hwl_b@n@, 0;\n" : ""), n);
    }
    const Site site{"%hwl_p" + n, "%hwl_v" + n, {}};
    out += body(".reg .b64 " + site.state + ";\n.reg .b32 " +
                    site.page + ";\n", n);
    const auto row = plan_.rows.find(line_);
    const auto last = row == plan_.rows.end() ? std::string("%hbfsim_w_l") : "%hbfsim_w_r" + text(row->second);
    // The load goes first, so that the claim runs beside it, unless the load
    // overwrites its own address.
    const bool before = std::find(destinations.begin(), destinations.end(), op.base_register) != destinations.end();
    const std::string test = page_of(op, site.page, shift_) + count_access(op, site.page) +
                             "mov.b64 " + site.state + ", -1;\n"
                             "setp.lt.u32 %hwx_c, " + site.page + ", %hbfsim_w_pages;\n" + guard(op, "%hwx_c") +
                             (in_loop && !options_.reads
                                  ? "setp.ne.and.u32 %hwx_c, " + site.page + ", " + last + ", %hwx_c;\n"
                                  : std::string{}) +
                             // From here on: whether the lane's load is a request.
                             (options_.reads && options_.each_load ? "@!%hwx_c mov.u32 " + site.page + ", 0;\n"
                                                                   : std::string{});
    std::string code = in_loop && !options_.reads ? "mov.u32 " + last + ", " + site.page + ";\n" : std::string{};
    // %hwl_t: when the region's first page was read (ready units; 0: none).
    code += "setp.ne.u32 %hwx_p, %hwl_t" + region_ + ", 0;\n"
            "mov.u64 %hwx_x, %globaltimer;\n"
            "shr.u64 %hwx_x, %hwx_x, " + text(fs::kReadyUnitShift) + ";\n"
            "@!%hwx_p cvt.u32.u64 %hwl_t" + region_ + ", %hwx_x;\n"
            "or.b32 %hwl_t" + region_ + ", %hwl_t" + region_ + ", 1;\n"
            "activemask.b32 %hwx_am;\n" + claim_inputs() +
            (options_.reads ? request(op, site.page, "%hwl_b" + region_) +
                                  (options_.each_load ? "selp.b32 " + site.page + ", 1, 0, %hwx_h;\n" : std::string{})
                            : "setp.eq.u32 %hwx_h, %hwx_u, %hwx_u;\n" + issue(site.page, site.state) +
                                  (in_loop ? read_ahead(op, stream.bytes) : std::string{}));
    if (!before) out += native + "\n";
    out += body("{ // HBFSim FAST wait: load @n@\n.reg .b64 %hwx_t;\n.reg .pred %hwx_c;\n", n) +
           branch_out(test, code, id) + body("}\n$L__hbfsim_wb_@n@:\n", n);
    if (before) out += native + "\n";
    region_sites_.push_back(site);
    loaded_.insert(destinations.begin(), destinations.end());
    const auto index = region_sites_.size() - 1;
    for (const auto& reg : destinations) sites_of_[reg] = {index};
    if (stream.place == Plan::Stream::First) {
        run_first_ = index;
        run_registers_ = {destinations.begin(), destinations.end()};
    } else if (stream.place == Plan::Stream::Last && !options_.reads) {
        // The run's loads read the pages of its first and its last one.
        run_registers_.insert(destinations.begin(), destinations.end());
        for (const auto& reg : run_registers_) sites_of_[reg] = {run_first_, index};
        run_registers_.clear();
    }
    // The region's last load tells when its data has arrived.
    const auto width = destinations.empty()    ? 0U
                       : destination_bits != 0 ? static_cast<std::uint32_t>(destination_bits) / 8
                                               : static_cast<std::uint32_t>(op.bytes / destinations.size());
    data_ = width == 4   ? "setp.eq.b32 %hwx_p, " + destinations[0] + ", 0x9E3779B9;\n"
            : width == 8 ? "setp.eq.b64 %hwx_p, " + destinations[0] + ", 0x9E3779B97F4A7C15;\n"
                         : std::string{};
    site_data_.push_back(data_);
    return out;
}

// The lines that this pass through the loop and the next one read, one per lane,
// as far as they lie in the page at hand. Not in a run without waits, whose loads
// take their native way.
std::string Emitter::read_ahead(const PtxMemoryOp& op, std::uint32_t pass_bytes) const
{
    if (pass_bytes == 0) return {};
    constexpr std::uint32_t kLine = 128, kMapped = 12;  // log2 of the smallest page that is mapped as a whole
    return "add.s64 %hwx_x, " + op.base_register + ", " + text(op.offset) + ";\n"
           "mov.u32 %hwx_u, %laneid;\n"
           "setp.lt.u32 %hwx_h, %hwx_u, " + text((2 * pass_bytes + kLine - 1) / kLine) + ";\n"
           "mad.wide.u32 %hwx_y, %hwx_u, " + text(kLine) + ", %hwx_x;\n"
           "xor.b64 %hwx_x, %hwx_x, %hwx_y;\n"
           "shr.u64 %hwx_x, %hwx_x, " + text(kMapped) + ";\n"
           "setp.eq.and.u64 %hwx_h, %hwx_x, 0, %hwx_h;\n" + view("u32", "%hwx_u", offsetof(fs::WaitView, zero_injected)) +
           "setp.eq.and.u32 %hwx_h, %hwx_u, 0, %hwx_h;\n"
           "@%hwx_h prefetch.global.L2 [%hwx_y];\n";
}

bool Emitter::needs_part(const std::set<std::string>& used) const
{
    std::set<std::size_t> sites;
    for (const auto& reg : used) {
        if (const auto at = sites_of_.find(reg); at != sites_of_.end()) sites.insert(at->second.begin(), at->second.end());
    }
    return sites.size() < region_sites_.size();
}

// The rest of the wait for loads whose pages an earlier use, or a branch, has claimed.
std::string Emitter::wait_held(std::uint64_t id, const std::set<std::string>& used)
{
    const auto now = [&](const std::set<std::string>& registers) {
        return used.empty() || std::any_of(used.begin(), used.end(), [&](const auto& reg) { return registers.contains(reg); });
    };
    std::string open, code = "mov.u32 %hwx_nd, 0;\n";
    std::set<std::string> regions;
    std::erase_if(held_, [&](const Held& held) {
        if (!now(held.registers)) return false;
        regions.insert(held.region);
        code += "setp.ne.u32 %hwx_p, %hwl_t" + held.region + ", 0;\n"
                "selp.b32 %hwx_w, " + held.deadline + ", 0, %hwx_p;\n" + later("%hwx_nd", "%hwx_w");
        return true;
    });
    for (const auto& region : regions) open += "or.b32 %hwx_u, %hwx_u, %hwl_t" + region + ";\n";
    if (!carried_.empty() && now(carried_)) {
        open += "or.b32 %hwx_u, %hwx_u, %hbfsim_w_k;\n";
        code += later("%hwx_nd", "%hbfsim_w_k") + "mov.b32 %hbfsim_w_k, 0;\n";
        carried_.clear();
    }
    if (open.empty()) return {};
    return body("{ // HBFSim FAST wait: use @n@\n.reg .b32 %hwx_u;\n.reg .pred %hwx_c;\n", text(id)) +
           branch_out("mov.b32 %hwx_u, 0;\n" + open + "setp.ne.u32 %hwx_c, %hwx_u, 0;\n",
                      code + "setp.eq.u32 %hwx_c, %hwx_nd, 0;\n@%hwx_c bra $L__hbfsim_wd_@n@;\n" + sleep(), id) +
           body("}\n$L__hbfsim_wb_@n@:\n", text(id));
}

// Claims of the region's pages; the latest deadline of the sites not in 'apart' is
// in %hwx_nd (0: none), the others' are in their page registers. data: first wait
// for the value of the last load that is not apart.
std::string Emitter::claim_region(const std::set<std::size_t>& apart, bool data)
{
    data_.clear();
    for (auto k = region_sites_.size(); data && k-- > 0;) {
        if (!apart.contains(k)) { data_ = site_data_[k]; break; }
    }
    // With options_.reads the region has one deadline. A load that made no
    // request (its page register is 0) needs none of it.
    std::string split;
    if (options_.reads && !apart.empty()) {
        split = "mov.u32 %hwx_w, 0;\n";
        for (std::size_t k = 0; k < region_sites_.size(); ++k) {
            const auto& page = region_sites_[k].page;
            split += apart.contains(k) ? "redux.sync.max.u32 %hwx_u, " + page + ", %hwx_am;\n"
                                         "setp.ne.u32 %hwx_p, %hwx_u, 0;\n"
                                         "selp.b32 " + page + ", %hwx_nd, 0, %hwx_p;\n"
                                       : "max.u32 %hwx_w, %hwx_w, " + page + ";\n";
        }
        split += "redux.sync.max.u32 %hwx_w, %hwx_w, %hwx_am;\n"
                 "setp.eq.u32 %hwx_p, %hwx_w, 0;\n"
                 "@%hwx_p mov.u32 %hwx_nd, 0;\n";
    }
    return "mov.u32 %hwx_nd, 0;\n"
           "mov.u32 %hwx_now, %hwl_t" + region_ + ";\n"
           "activemask.b32 %hwx_am;\n" + claim_inputs() +
           view("u32", "%hwx_u", offsetof(fs::WaitView, zero_injected)) +
           "setp.ne.u32 %hwx_zr, %hwx_u, 0;\n" +
           // From here on, only the claims hold the warp back.
           (data_.empty() || options_.reads
                ? std::string{}
                : skip_if_zero("$L__hbfsim_wzd_@n@") + clock_after("%hwx_de", data_, "%hwx_now", "wzf") +
                      "$L__hbfsim_wzd_@n@:\n") +
           (options_.reads ? served("%hwl_b" + region_, "%hwx_t0", false) + split
                           : claim(region_sites_, "%hwx_t0", false, apart));
}

std::string Emitter::settle_loads(std::uint64_t id, const std::set<std::string>& used)
{
    // Sites whose loads this use does not name.
    std::set<std::size_t> apart;
    std::string out;
    if (options_.each_load) {
        out = wait_held(id + 2'000'000'000ULL, used);
        if (!used.empty()) {
            for (std::size_t k = 0; k < region_sites_.size(); ++k) apart.insert(k);
            for (const auto& reg : used) {
                if (const auto at = sites_of_.find(reg); at != sites_of_.end()) for (const auto k : at->second) apart.erase(k);
            }
        }
    }
    if (apart.size() < region_sites_.size()) {
        const std::string code = claim_region(apart, true) +
                                 "setp.eq.u32 %hwx_c, %hwx_nd, 0;\n"
                                 "@%hwx_c bra $L__hbfsim_wd_@n@;\n" + sleep();
        out += body("{ // HBFSim FAST wait: use @n@\n.reg .pred %hwx_c;\n", text(id)) +
               branch_out("setp.ne.u32 %hwx_c, %hwl_t" + region_ + ", 0;\n", code, id) +
               body("}\n$L__hbfsim_wb_@n@:\n", text(id));
        for (const auto k : apart) {
            Held held{region_sites_[k].page, region_, {}};
            for (const auto& [reg, sites] : sites_of_) if (sites.contains(k)) held.registers.insert(reg);
            held_.push_back(std::move(held));
        }
        close_region();
    }
    loaded_ = carried_;
    for (const auto& held : held_) loaded_.insert(held.registers.begin(), held.registers.end());
    for (const auto& [reg, sites] : sites_of_) loaded_.insert(reg);
    return out;
}

void Emitter::close_region()
{
    region_sites_.clear();
    region_.clear();
    sites_of_.clear();
    site_data_.clear();
    data_.clear();
}

std::string Emitter::carry(std::uint64_t id)
{
    std::string out;
    const auto block = [&](const std::string& test, const std::string& code, std::uint64_t n) {
        return body("{ // HBFSim FAST wait: carry @n@\n.reg .pred %hwx_c;\n", text(n)) +
               branch_out("setp.ne.u32 %hwx_c, %hwl_t" + test + ", 0;\n", code, n) + body("}\n$L__hbfsim_wb_@n@:\n", text(n));
    };
    if (!region_sites_.empty()) out += block(region_, claim_region({}, false) + later("%hbfsim_w_k", "%hwx_nd"), id);
    std::map<std::string, std::string> held;
    for (const auto& h : held_) held[h.region] += later("%hbfsim_w_k", h.deadline);
    for (std::uint64_t n = id + 3'000'000'000ULL; const auto& [region, code] : held) out += block(region, code, n += 1'000'000'000ULL);
    carried_ = loaded_;
    held_.clear();
    close_region();
    return out;
}

void Emitter::branch_to(const std::string& label, bool always)
{
    ahead_[label].insert(carried_.begin(), carried_.end());
    if (!always) return;
    carried_.clear();
    loaded_.clear();
}

void Emitter::join(const std::string& label)
{
    if (const auto at = ahead_.find(label); at != ahead_.end()) carried_.insert(at->second.begin(), at->second.end());
    loaded_ = carried_;
}

// The code that branch_out() set aside, for the end of the kernel.
// The code with every labelled block marked as one that hardly runs.
std::string Emitter::rarely(const std::string& code) const
{
    if (!options_.frequency) return code;
    static const std::regex label(R"((^|\n)([ \t]*\$L__hbfsim_[\w@]+:)(?=\n))");
    return std::regex_replace(code, label, "$1$2\n.pragma \"frequency 1\";");
}

std::string Emitter::finish()
{
    if (cold_.empty()) return {};
    return "    ret;\n" + std::exchange(cold_, {});
}

// %hwx_x = the launch's slot of the settle area, %hwx_p = this run shares a link.
std::string Emitter::launch_slot() const
{
    return view("u64", "%hwx_x", offsetof(fs::WaitView, area)) +
           "setp.ne.u64 %hwx_p, %hwx_x, 0;\n" + launch_number("%hwx_y") +
           "and.b64 %hwx_y, %hwx_y, " + text(fs::kLaunchSlots - 1) + ";\n"
           "mul.lo.s64 %hwx_y, %hwx_y, " + text(sizeof(fs::LaunchSlot)) + ";\n"
           "add.s64 %hwx_x, %hwx_x, %hwx_y;\n"
           "add.s64 %hwx_x, %hwx_x, " + text(offsetof(fs::Area, slots)) + ";\n" +
           view("u32", "%hwx_u", offsetof(fs::WaitView, shared)) + "setp.ne.and.u32 %hwx_p, %hwx_u, 0, %hwx_p;\n";
}

// A link that several clients share (fast_settle::LinkMailbox). The kernel has
// waited as if the link were its own. The last warp of the launch asks the
// link's host for the launch's place among all clients and waits for what is
// left. A client that is alone asks nothing.
std::string Emitter::share_link() const
{
    const auto totals = [](std::size_t field) { return "[%hwx_a+" + text(offsetof(fs::Area, totals) + field) + "]"; };
    const std::string out = "$L__hbfsim_wu_@n@";
    return "{\n.reg .b64 %hwx_x, %hwx_y, %hwx_a, %hwx_m, %hwx_b, %hwx_n;\n"
           ".reg .b32 %hwx_u, %hwx_w, %hwx_am, %hwx_r;\n.reg .pred %hwx_p, %hwx_h;\n" + launch_slot() +
           "@!%hwx_p bra " + out + ";\n" + view("u64", "%hwx_a", offsetof(fs::WaitView, area)) +
           "activemask.b32 %hwx_am;\n"
           "redux.sync.add.u32 %hwx_r, %hbfsim_w_pn, %hwx_am;\n"
           "mov.u32 %hwx_u, %lanemask_lt;\nand.b32 %hwx_u, %hwx_u, %hwx_am;\n"
           "setp.ne.u32 %hwx_p, %hwx_u, 0;\n"
           "@%hwx_p bra " + out + ";\n"
           // first touches << 32 | threads that arrived
           "popc.b32 %hwx_w, %hwx_am;\n"
           "mov.b64 %hwx_y, {%hwx_w, %hwx_r};\n"
           "atom.relaxed.gpu.global.add.u64 %hwx_b, [%hwx_x+" + text(offsetof(fs::LaunchSlot, packed)) + "], %hwx_y;\n"
           "add.u64 %hwx_y, %hwx_b, %hwx_y;\n"
           "mov.b64 {%hwx_w, %hwx_r}, %hwx_y;\n"
           "mov.u32 %hwx_u, %nctaid.x;\nmov.u32 %hwx_am, %nctaid.y;\nmul.lo.u32 %hwx_u, %hwx_u, %hwx_am;\n"
           "mov.u32 %hwx_am, %nctaid.z;\nmul.lo.u32 %hwx_u, %hwx_u, %hwx_am;\n"
           "mov.u32 %hwx_am, %ntid.x;\nmul.lo.u32 %hwx_u, %hwx_u, %hwx_am;\n"
           "mov.u32 %hwx_am, %ntid.y;\nmul.lo.u32 %hwx_u, %hwx_u, %hwx_am;\n"
           "mov.u32 %hwx_am, %ntid.z;\nmul.lo.u32 %hwx_u, %hwx_u, %hwx_am;\n"
           "setp.ne.u32 %hwx_p, %hwx_u, %hwx_w;\n"
           "@%hwx_p bra " + out + ";\n"
           // The last warp. The slot serves another launch later.
           "ld.relaxed.gpu.global.u64 %hwx_b, [%hwx_x+" + text(offsetof(fs::LaunchSlot, start)) + "];\n"
           "not.b64 %hwx_b, %hwx_b;\n"
           "mov.b64 %hwx_y, 0;\n"
           "st.relaxed.gpu.global.u64 [%hwx_x+" + text(offsetof(fs::LaunchSlot, packed)) + "], %hwx_y;\n"
           "st.relaxed.gpu.global.u64 [%hwx_x+" + text(offsetof(fs::LaunchSlot, start)) + "], %hwx_y;\n"
           "ld.relaxed.gpu.global.u64 %hwx_m, " + totals(offsetof(fs::Totals, shared_mailboxes)) + ";\n"
           "setp.eq.u64 %hwx_p, %hwx_m, 0;\n"
           "@%hwx_p bra " + out + ";\n"
           "ld.relaxed.sys.global.u64 %hwx_y, [%hwx_m+" + text(fs::kLinkPeersSlot * sizeof(fs::LinkMailbox)) + "];\n"
           "setp.eq.u64 %hwx_p, %hwx_y, 0;\n"
           "setp.eq.or.u32 %hwx_p, %hwx_r, 0, %hwx_p;\n" + view("u32", "%hwx_u", offsetof(fs::WaitView, zero_injected)) +
           "setp.ne.or.u32 %hwx_p, %hwx_u, 0, %hwx_p;\n"
           "@%hwx_p bra " + out + ";\n" + launch_number("%hwx_y") +
           "and.b64 %hwx_y, %hwx_y, " + text(fs::kLaunchSlots - 1) + ";\n"
           "mad.lo.s64 %hwx_m, %hwx_y, " + text(sizeof(fs::LinkMailbox)) + ", %hwx_m;\n"
           // Keep an absolute deadline. With block frequency hints, ptxas can
           // read the start clock again inside a loop that subtracts it from
           // the current clock. The unsigned difference can then underflow.
           ".reg .b64 %hwx_deadline;\n"
           "mov.u64 %hwx_n, %globaltimer;\n"
           "add.u64 %hwx_deadline, %hwx_n, 5000000000;\n"
           "sub.s64 %hwx_y, %hwx_n, %hwx_b;\n"
           "st.relaxed.sys.global.u64 [%hwx_m+" + text(offsetof(fs::LinkMailbox, elapsed_ns)) + "], %hwx_y;\n"
           "cvt.u64.u32 %hwx_y, %hwx_r;\n"
           "st.release.sys.global.u64 [%hwx_m+" + text(offsetof(fs::LinkMailbox, pages)) + "], %hwx_y;\n"
           "$L__hbfsim_wt_@n@:\n"
           "ld.acquire.sys.global.u64 %hwx_y, [%hwx_m+" + text(offsetof(fs::LinkMailbox, pages)) + "];\n"
           "setp.eq.u64 %hwx_p, %hwx_y, 0;\n"
           "@%hwx_p bra $L__hbfsim_wg_@n@;\n"
           "mov.u64 %hwx_y, %globaltimer;\n"
           // A signed delta also handles a timer wrap during the five seconds.
           "sub.s64 %hwx_y, %hwx_y, %hwx_deadline;\n"
           "setp.gt.s64 %hwx_p, %hwx_y, 0;\n"
           "@%hwx_p trap;\n"
           "nanosleep.u32 128;\n"
           "bra $L__hbfsim_wt_@n@;\n"
           "$L__hbfsim_wg_@n@:\n"
           "ld.relaxed.sys.global.u64 %hwx_y, [%hwx_m+" + text(offsetof(fs::LinkMailbox, duration_ns)) + "];\n"
           "setp.eq.u64 %hwx_p, %hwx_y, 0;\n"  // the host's reservation failed
           "@%hwx_p trap;\n" + view("u32", "%hwx_u", offsetof(fs::WaitView, service)) +
           "mul.wide.u32 %hwx_x, %hwx_u, " + text(1U << fs::kReadyUnitShift) + ";\n"
           "add.s64 %hwx_y, %hwx_y, %hwx_x;\n"
           "add.s64 %hwx_y, %hwx_y, %hwx_b;\n"
           "sub.s64 %hwx_b, %hwx_y, %hwx_n;\n"
           "setp.le.s64 %hwx_p, %hwx_b, 0;\n"
           "@%hwx_p bra " + out + ";\n"
           "red.relaxed.gpu.global.add.u64 " + totals(offsetof(fs::Totals, delay_ns)) + ", %hwx_b;\n"
           "red.relaxed.gpu.global.add.u64 " + totals(offsetof(fs::Totals, latency_ns)) + ", %hwx_b;\n"
           "red.relaxed.gpu.global.add.u64 " + totals(offsetof(fs::Totals, realized_ns)) + ", %hwx_b;\n" +
           view("u64", "%hwx_a", offsetof(fs::WaitView, timing)) +
           "red.relaxed.gpu.global.add.u64 [%hwx_a+" + text(offsetof(DeviceTimingState, charged_wait_ns)) + "], %hwx_b;\n"
           "red.relaxed.gpu.global.add.u64 [%hwx_a+" + text(offsetof(DeviceTimingState, realized_wait_ns)) + "], %hwx_b;\n"
           "red.relaxed.gpu.global.add.u64 [%hwx_a+" + text(offsetof(DeviceTimingState, critical_wait_ns)) + "], %hwx_b;\n"
           "$L__hbfsim_wh2_@n@:\n"
           "mov.u64 %hwx_x, %globaltimer;\n"
           "setp.ge.u64 %hwx_p, %hwx_x, %hwx_y;\n"
           "@%hwx_p bra " + out + ";\n"
           "nanosleep.u32 256;\n"
           "bra $L__hbfsim_wh2_@n@;\n" + out + ":\n}\n";
}

// The launch's first entry and last exit, for runs that compare the time a
// kernel holds the GPU with another model's (fast_flash::State::span).
std::string Emitter::span(bool enter) const
{
    constexpr auto at = offsetof(fs::Area, flash) + offsetof(hbfsim::fast_flash::State, span);
    const auto word = [](std::size_t i) { return "[%hwx_x+" + text(at + 8 * i) + "]"; };
    std::string code = "{\n.reg .b64 %hwx_x, %hwx_y, %hwx_a;\n.reg .b32 %hwx_u, %hwx_am, %hwx_ep;\n.reg .pred %hwx_p, %hwx_h;\n" +
                       view("u64", "%hwx_a", offsetof(fs::WaitView, area)) + epoch() +
                       // As fast_settle::wait_slot(): the second half of the ring for launches from a graph.
                       "and.b32 %hwx_u, %hwx_ep, " + text(hbfsim::fast_flash::kSpanRing / 2 - 1) + ";\n"
                       "shr.u32 %hwx_am, %hwx_ep, 31;\n"
                       "mad.lo.u32 %hwx_u, %hwx_am, " + text(hbfsim::fast_flash::kSpanRing / 2) + ", %hwx_u;\n"
                       "mad.wide.u32 %hwx_x, %hwx_u, 32, %hwx_a;\n"
                       "activemask.b32 %hwx_am;\n"
                       "mov.u32 %hwx_u, %lanemask_lt;\n"
                       "and.b32 %hwx_u, %hwx_u, %hwx_am;\n"
                       "setp.eq.u32 %hwx_h, %hwx_u, 0;\n"
                       "setp.ne.and.u64 %hwx_h, %hwx_a, 0, %hwx_h;\n";
    if (!enter) {
        return code + "mov.u64 %hwx_y, %globaltimer;\n"
                      "@%hwx_h red.relaxed.gpu.global.max.u64 " + word(2) + ", %hwx_y;\n}\n";
    }
    return code + "{\n.reg .b64 %hwx_z;\n"
                  "mov.b64 %hwx_z, -1;\n"
                  "cvt.u64.u32 %hwx_y, %hwx_ep;\n"
                  "@%hwx_h atom.relaxed.gpu.global.max.u64 %hwx_z, " + word(0) + ", %hwx_y;\n"
                  "setp.lt.u64 %hwx_p, %hwx_z, %hwx_y;\n"
                  "mov.u64 %hwx_y, %globaltimer;\n"
                  "@%hwx_p st.relaxed.gpu.global.u64 " + word(1) + ", %hwx_y;\n}\n}\n";
}

std::string Emitter::leave(std::uint64_t id)
{
    // A block does not retire before its reads complete. The launch is counted
    // by its first thread.
    std::string counts;
    if (count_) {
        counts = "{\n.reg .b64 %hwx_x, %hwx_y;\n.reg .b32 %hwx_u, %hwx_am;\n.reg .pred %hwx_p;\n"
                 "ld.global.u32 %hwx_u, [__hbfsim_access_accounting_config+" +
                     text(offsetof(hbfsim::device::AccessAccountingConfig, enabled)) + "];\n"
                 "setp.eq.u32 %hwx_p, %hwx_u, 0;\n"
                 "@%hwx_p bra $L__hbfsim_wy_@n@;\n"
                 // One lane adds the warp's sums.
                 "activemask.b32 %hwx_am;\n"
                 "mov.u32 %hwx_u, %lanemask_lt;\n"
                 "and.b32 %hwx_u, %hwx_u, %hwx_am;\n"
                 "setp.eq.u32 %hwx_p, %hwx_u, 0;\n";
        counts += by_sm("%hwx_y");
        for (const auto& [reg, field] : {std::pair{"%hbfsim_w_cn", offsetof(fs::AccessBySm, accesses)},
                                         std::pair{"%hbfsim_w_cb", offsetof(fs::AccessBySm, bytes)}}) {
            counts += "redux.sync.add.u32 %hwx_u, " + std::string(reg) + ", %hwx_am;\n"
                      "cvt.u64.u32 %hwx_x, %hwx_u;\n"
                      "@%hwx_p red.relaxed.gpu.global.add.u64 [%hwx_y+" + text(field) + "], %hwx_x;\n";
        }
        counts += "$L__hbfsim_wy_@n@:\n}\n";
    }
    if (options_.flash) counts += span(false);
    if (options_.shared_link) counts += rarely(share_link());
    return wait_group({}, 0, true, id) + body(counts, text(id)) +
           body("{\n.reg .b64 %hwx_x, %hwx_y;\n.reg .b32 %hwx_u, %hwx_w;\n.reg .pred %hwx_p;\n"
                "mov.u32 %hwx_u, %ctaid.x;\n"
                "setp.ne.u32 %hwx_p, %hwx_u, 0;\n"
                "@%hwx_p bra $L__hbfsim_wz_@n@;\n"
                "mov.u32 %hwx_w, %ctaid.y;\nor.b32 %hwx_u, %hwx_u, %hwx_w;\n"
                "mov.u32 %hwx_w, %ctaid.z;\nor.b32 %hwx_u, %hwx_u, %hwx_w;\n"
                "mov.u32 %hwx_w, %tid.x;\nor.b32 %hwx_u, %hwx_u, %hwx_w;\n"
                "mov.u32 %hwx_w, %tid.y;\nor.b32 %hwx_u, %hwx_u, %hwx_w;\n"
                "mov.u32 %hwx_w, %tid.z;\nor.b32 %hwx_u, %hwx_u, %hwx_w;\n" +
                    view("u64", "%hwx_x", offsetof(fs::WaitView, area)) +
                "setp.ne.u32 %hwx_p, %hwx_u, 0;\n"
                "setp.eq.or.u64 %hwx_p, %hwx_x, 0, %hwx_p;\n"
                "@%hwx_p bra $L__hbfsim_wz_@n@;\n"
                "mov.u64 %hwx_y, 1;\n"
                "red.relaxed.gpu.global.add.u64 [%hwx_x+" +
                    text(offsetof(fs::Area, totals) + offsetof(fs::Totals, launches)) + "], %hwx_y;\n"
                "$L__hbfsim_wz_@n@:\n}\n", text(id));
}

}  // namespace hbfsim::ptx::wait
