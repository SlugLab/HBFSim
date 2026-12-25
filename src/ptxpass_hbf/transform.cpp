#include "transform.hpp"

#include <hbfsim/fast_settle.hpp>
#include <cctype>

#include "capacity_emit.hpp"

#include "ptx_memory_op.hpp"
#include "ptx_source.hpp"
#include "tma_transform.hpp"
#include "serial_loop.hpp"
#include "flash_emit.hpp"
#include "inline_calls.hpp"
#include "launch_number.hpp"
#include "wait_emit.hpp"
#include <hbfsim/device_cc.hpp>
#include <hbfsim/fast_latency.hpp>
#include <hbfsim/fast_prefilter.hpp>
#include <hbfsim/fast_settle.hpp>
#include <hbfsim/timing_future_abi.hpp>
#if defined(HBFSIM_ENABLE_TIMING_FUTURES)
#include "future_transform.hpp"
#endif
#include "ptx_hash.hpp"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <unistd.h>
#include <vector>
#include <iomanip>
#include <map>

#if defined(HBFSIM_HAVE_DEVICE_HELPER_PTX)
#include "hbf_device_ptx.hpp"
#include "hbf_tma_ptx.hpp"
#endif

#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace hbfsim::ptx {
namespace {

#define HBFSIM_STRINGIFY_DETAIL(value) #value
#define HBFSIM_STRINGIFY(value) HBFSIM_STRINGIFY_DETAIL(value)

#if !defined(HBFSIM_DEVICE_PTX_ARCHITECTURE)
#define HBFSIM_DEVICE_PTX_ARCHITECTURE 120
#endif

constexpr std::string_view kDevicePtxArchitecture =
    HBFSIM_STRINGIFY(HBFSIM_DEVICE_PTX_ARCHITECTURE);
constexpr unsigned kDevicePtxArchitectureNumber =
    HBFSIM_DEVICE_PTX_ARCHITECTURE;

std::string device_ptx_target()
{
    return "sm_" + std::string{kDevicePtxArchitecture};
}

bool has_compatible_device_target(const std::string& ptx)
{
    static const std::regex target(
        R"(^\s*\.target\s+sm_([0-9]+)(a?)(?:\s|,|$))",
        std::regex::multiline);
    std::smatch match;
    if (!std::regex_search(ptx, match, target) ||
        match[1].str() != kDevicePtxArchitecture) {
        return false;
    }
    const auto suffix = match[2].str();
    return suffix.empty() ||
           (suffix == "a" && kDevicePtxArchitectureNumber >= 90);
}

bool unsupported_memory_instruction(const std::string& line,
                                    std::string& opcode)
{
    static const std::regex expression(
        // The `cp.async` and `cp.reduce.async` alternatives require `.global`
        // in the opcode on purpose. The same families carry pure
        // synchronisation forms -- cp.async.commit_group, cp.async.wait_group,
        // cp.async.bulk.wait_group -- which touch no memory and must not be
        // reported as unsupported memory operations.
        //
        // The bulk TENSOR families (cp.async.bulk.tensor.,
        // cp.reduce.async.bulk.tensor., cp.async.bulk.prefetch.tensor.) are
        // excluded by the lookaheads: tma_statement() below matches them and
        // the TMA path reports them, with a reason, until the device helpers
        // its rewrite calls exist.
        //
        // A global load or store only reaches this scan when the rewriter
        // could not consume it: every rewritten access takes the `continue`
        // above. So `ld.global` and `st.global` must be matched here, not
        // excluded. They used to carry a `(?!global)` lookahead, which made an
        // unparsable global access invisible: it was neither rewritten nor
        // counted, while the kernel was still reported as instrumented. A
        // fixture with three such statements measured 0 rewritten and 0
        // unsupported before this change.
        R"(^\s*(?:@!?%[A-Za-z0-9_$]+\s+)?((?:atom|red)\.global\S*|ld\.\S*|st\.\S*|cp\.async(?!\.bulk\.tensor\.|\.bulk\.prefetch\.tensor\.)\S*\.global\S*|cp\.reduce\.async(?!\.bulk\.tensor\.)\S*\.global\S*|tex\S*|suld\S*|sust\S*|asm(?:\s+volatile)?\s*\().*;\s*(?://.*)?$)");
    std::smatch match;
    if (!std::regex_match(line, match, expression)) {
        return false;
    }
    opcode = match[1].str();
    return true;
}

// Bulk tensor copies: TMA loads, stores, reductions and L2 prefetches.
bool tma_statement(const std::string& line, std::string& opcode)
{
    static const std::regex expression(
        R"(^\s*(?:@!?%[A-Za-z0-9_$]+\s+)?((?:cp\.async\.bulk\.tensor|cp\.reduce\.async\.bulk\.tensor|cp\.async\.bulk\.prefetch\.tensor)\.\S*)\s.*;\s*(?://.*)?$)");
    std::smatch match;
    if (!std::regex_match(line, match, expression)) {
        return false;
    }
    opcode = match[1].str();
    return true;
}

// Preserve the precise rejection in the module manifest.
std::string tma_status(const std::string& ptx, const std::string& kernel)
{
    try {
        const auto result = transform_tma(ptx, kernel, {}, true);
        if (!result.rejection_reason.empty()) {
            return "tma_rejected:" + result.rejection_reason;
        }
        if (!result.modified) {
            return "tma_not_recognised";
        }
        return "tma_rejected:live_helper_unavailable";
    } catch (const ParseError& error) {
        return std::string{"tma_parse_error: "} + error.what();
    } catch (const std::exception& error) {
        return std::string{"tma_transform_error: "} + error.what();
    }
}

using detail::code_without_comments;

std::string joined_statement(const std::string& pending,
                             const std::string& line,
                             bool& inside_block_comment)
{
    auto trimmed = code_without_comments(line, inside_block_comment);
    if (pending.empty()) {
        return trimmed;
    }
    const auto first = trimmed.find_first_not_of(" \t");
    if (first == std::string::npos) {
        return pending;
    }
    trimmed.erase(0, first);
    return pending + " " + trimmed;
}

// A PTX statement may be written across several physical lines. The rewrite
// path matches per line, which is enough for the forms it rewrites, but the
// unsupported scan must see whole statements: an asynchronous copy split
// across two lines matches neither line on its own, so scanning per line lets
// it through unreported, and if the same kernel also holds an ordinary
// ld.global the module is still marked instrumented. The launch then proceeds
// with an unreported access, which is the fail-open case the scan exists to
// prevent.
bool statement_is_open(const std::string& text)
{
    const auto last = text.find_last_not_of(" \t\r");
    if (last == std::string::npos) {
        return false;
    }
    // Debug location directives end at the newline, without a semicolon.
    // Joining one to the next instruction would hide that memory access.
    const auto first = text.find_first_not_of(" \t\r");
    if (text.compare(first, 4, ".loc") == 0 &&
        (first + 4 == text.size() || text[first + 4] == ' ' ||
         text[first + 4] == '\t')) {
        return false;
    }
    const auto character = text[last];
    return character != ';' && character != '{' && character != '}' &&
           character != ':';
}

std::string replace_address(const PtxMemoryOp& op,
                            const std::string& scratch)
{
    static const std::regex address(
        R"(\[\s*%rd[A-Za-z0-9_$]*(?:\s*[+-]\s*-?(?:0[xX])?[0-9A-Fa-f]+)?\s*\])");
    if (!op.source_size.empty()) {
        // Asynchronous copy: the first bracket is the shared-memory
        // destination, which may itself be a %rd register. Replace only the
        // global source that follows it.
        const auto source_begin =
            op.original_line.find(']', op.original_line.find('[')) + 1;
        return op.original_line.substr(0, source_begin) +
               std::regex_replace(op.original_line.substr(source_begin),
                                  address, "[" + scratch + "]",
                                  std::regex_constants::format_first_only);
    }
    return std::regex_replace(op.original_line, address, "[" + scratch + "]",
                              std::regex_constants::format_first_only);
}

bool defines_function(const std::string& ptx, const std::string& name)
{
    const std::regex definition(
        R"(\.(?:visible\s+)?func(?:\s+\([^{};]*\))?\s+)" + name +
        R"(\s*\()",
        std::regex::ECMAScript);
    return std::regex_search(ptx, definition);
}

bool defines_device_helper_marker(const std::string& ptx)
{
    static const std::regex definition(
        R"(\.(?:visible\s+)?(?:global|const)[^;\n]*\b__hbfsim_device_helper_marker\b[^;\n]*;)");
    return std::regex_search(ptx, definition);
}

void append_device_helper(std::string& ptx, bool trusted_existing_helper, bool tma)
{
    const bool marker = defines_device_helper_marker(ptx);
    const bool resolver = defines_function(ptx, "__hbfsim_resolve");
    const bool fault = defines_function(ptx, "__hbfsim_fault");
    if (marker || resolver || fault) {
#if defined(HBFSIM_HAVE_DEVICE_HELPER_PTX)
        const bool exact_helper =
            trusted_existing_helper && marker && resolver && fault &&
            (ptx.find(kEmbeddedDevicePtx) != std::string::npos ||
             ptx.find(kEmbeddedTmaDevicePtx) != std::string::npos);
        if (exact_helper) {
            if (tma && ptx.find(kEmbeddedTmaDevicePtx) == std::string::npos)
                ptx.replace(ptx.find(kEmbeddedDevicePtx), std::string_view{kEmbeddedDevicePtx}.size(),
                            kEmbeddedTmaDevicePtx);
            return;
        }
#endif
        throw std::runtime_error(
            "PTX module collides with the reserved HBFSim device ABI");
    }
    const auto expected_target = device_ptx_target();
    if (!has_compatible_device_target(ptx)) {
        throw std::runtime_error(
            "HBFSim device helper built for " + expected_target +
            " cannot instrument a PTX module with a different baseline target");
    }
#if defined(HBFSIM_HAVE_DEVICE_HELPER_PTX)
    const auto address_size = ptx.find(".address_size");
    const auto newline = address_size == std::string::npos
                             ? std::string::npos
                             : ptx.find('\n', address_size);
    const auto insertion = newline == std::string::npos ? 0 : newline + 1;
    std::string helper{"\n// HBFSim embedded device helper\n"};
    helper.append(tma ? kEmbeddedTmaDevicePtx : kEmbeddedDevicePtx);
    helper.push_back('\n');
    ptx.insert(insertion, helper);
#else
    throw std::runtime_error(
        "HBFSim device helper PTX was unavailable at build time");
#endif
}


// FAST settle mode (include/hbfsim/fast_settle.hpp). Registers shared by the
// sequences below are declared once per entry kernel by the prologue.
bool return_statement(const std::string& line, std::string& predicate,
                      std::string& opcode)
{
    static const std::regex expression(
        R"(^\s*((?:@!?%[A-Za-z0-9_$]+)?)\s*(ret|exit)(?:\.uni)?\s*;\s*(?://.*)?$)");
    std::smatch match;
    if (!std::regex_match(line, match, expression)) {
        return false;
    }
    predicate = match[1].str();
    opcode = match[2].str();
    return true;
}

std::string negated_predicate(const std::string& predicate)
{
    return predicate.starts_with("@!") ? "@" + predicate.substr(2)
                                       : "@!" + predicate.substr(1);
}

// Registers ptxas allocates for each entry of the unmodified module, by
// entry name; empty when ptxas is unavailable or fails. Cached per module
// text. The settle rule counts a launch's waves with the native register
// count, so the modeled delay follows the native kernel's occupancy.
std::map<std::string, int> native_entry_registers(const std::string& ptx,
                                                  const std::string& ptxas)
{
    static std::mutex mutex;
    static std::map<std::string, std::map<std::string, int>> cache;
    if (ptxas.empty()) {
        return {};
    }
    const auto digest = sha256(ptx);
    const std::string key(reinterpret_cast<const char*>(digest.data()), digest.size());
    {
        std::lock_guard lock(mutex);
        if (const auto found = cache.find(key); found != cache.end()) {
            return found->second;
        }
    }
    static const std::regex target(R"(^\s*\.target\s+(sm_[0-9]+a?))",
                                   std::regex::multiline);
    std::smatch target_match;
    std::map<std::string, int> registers;
    if (std::regex_search(ptx, target_match, target)) {
        const char* directory = std::getenv("TMPDIR");
        std::string base = std::string(directory != nullptr && *directory != '\0'
                                           ? directory
                                           : "/tmp") +
                           "/hbfsim-settle-XXXXXX";
        std::vector<char> name(base.begin(), base.end());
        name.push_back('\0');
        const int descriptor = ::mkstemp(name.data());
        if (descriptor >= 0) {
            const std::string input(name.data());
            const auto written = ::write(descriptor, ptx.data(), ptx.size());
            ::close(descriptor);
            if (written == static_cast<ssize_t>(ptx.size())) {
                const std::string command =
                    "'" + ptxas + "' -arch=" + target_match[1].str() + " -v '" + input +
                    "' -o '" + input + ".cubin' 2>&1";
                if (FILE* pipe = ::popen(command.c_str(), "r"); pipe != nullptr) {
                    std::string log;
                    std::array<char, 4096> chunk{};
                    while (const auto read = std::fread(chunk.data(), 1, chunk.size(), pipe)) {
                        log.append(chunk.data(), read);
                    }
                    if (::pclose(pipe) == 0) {
                        static const std::regex used(
                            R"(Compiling entry function '([^']+)'[\s\S]*?Used (\d+) registers)");
                        for (auto match = std::sregex_iterator(log.begin(), log.end(), used);
                             match != std::sregex_iterator(); ++match) {
                            registers[(*match)[1].str()] = std::stoi((*match)[2].str());
                        }
                    }
                }
            }
            ::unlink(input.c_str());
            ::unlink((input + ".cubin").c_str());
        }
    }
    std::lock_guard lock(mutex);
    cache.emplace(key, registers);
    return registers;
}

// Extra work of a claim (the first touch of a page in a launch):
//   Plain    none: one stack, no cache.
//   Striped  several stacks: count the page for its stack.
//   Cached   the pool is behind the HBM cache: a resident page is a hit.
// Striped and Cached read the page's directory word (arch_pool.hpp) next to
// the claim, so the common cases need no call and wait for nothing more.
enum class Claims { Plain, Striped, Cached };

Claims claims_of(const TransformRequest& request)
{
    return request.fast_cache ? Claims::Cached : request.fast_interleaved ? Claims::Striped : Claims::Plain;
}

// consume_mode: 0 plain settle; 1 consume wait; 2 computed stall. The
// consume variants take the view and the zero-wait flag from one call to
// __hbfsim_settle_enter2 (%hbfsim_sl_on: this run waits).
// registers: the entry's native register count (0 = unknown); the entry
// call derives the block's wave from it (fast_settle::block_wave).
std::string settle_prologue(int consume_mode = 0, int registers = 0, Claims claims = Claims::Plain)
{
    const bool cache = claims != Claims::Plain;
    // cache: the module models the HBM cache (fast_settle_cache.hpp); the
    // enter call traps on a cached area without it.
    const auto regs = std::to_string((static_cast<std::uint32_t>(registers > 0 ? registers : 0) &
                                      hbfsim::fast_settle::kRegistersMask) |
                                     (claims == Claims::Cached    ? hbfsim::fast_settle::kCacheEnterFlag
                                      : claims == Claims::Striped ? hbfsim::fast_settle::kStripedEnterFlag
                                                                  : 0U));
    // cache: the thread's sum of the warp's claim-call time (ns).
    // The page directory (arch_pool.hpp) and this launch's stack counters.
    using hbfsim::fast_settle::Area;
    const std::string cache_regs =
        !cache ? std::string{}
               : "    .reg .b32 %hbfsim_sl_cns;\n"
                 "    mov.u32 %hbfsim_sl_cns, 0;\n"
                 "    .reg .b32 %hbfsim_sl_chits;\n"
                 "    mov.u32 %hbfsim_sl_chits, 0;\n"
                 "    .reg .b64 %hbfsim_sl_dir, %hbfsim_sl_stk;\n"
                 "    .reg .pred %hbfsim_sl_hasdir;\n"
                 "    mov.b64 %hbfsim_sl_dir, 0;\n"
                 "    setp.ne.u64 %hbfsim_sl_hasdir, %hbfsim_sl_area, 0;\n"
                 "    @%hbfsim_sl_hasdir ld.global.u64 %hbfsim_sl_dir, [%hbfsim_sl_area+" +
                     std::to_string(offsetof(hbfsim::fast_settle::Descriptor, directory)) + "];\n"
                 "    setp.ne.u64 %hbfsim_sl_hasdir, %hbfsim_sl_dir, 0;\n" +
                     launch_number("%hbfsim_sl_stk") +
                 "    and.b64 %hbfsim_sl_stk, %hbfsim_sl_stk, " +
                     std::to_string(hbfsim::fast_settle::kLaunchSlots - 1) + ";\n"
                 "    mul.lo.u64 %hbfsim_sl_stk, %hbfsim_sl_stk, " +
                     std::to_string(sizeof(std::uint64_t) * hbfsim::arch::kMaxStacks) + ";\n"
                 "    add.u64 %hbfsim_sl_stk, %hbfsim_sl_stk, %hbfsim_sl_area;\n"
                 "    add.u64 %hbfsim_sl_stk, %hbfsim_sl_stk, " +
                     std::to_string(offsetof(Area, stack_pages)) + ";\n";
    if (consume_mode != 0) {
        return "    // HBFSim FAST settle: page-state view of this launch\n"
               "    .reg .b64 %hbfsim_sl_begin;\n"
               "    .reg .b64 %hbfsim_sl_span;\n"
               "    .reg .b64 %hbfsim_sl_states;\n"
               "    .reg .b64 %hbfsim_sl_area;\n"
               "    .reg .b64 %hbfsim_sl_last;\n"
               "    .reg .b32 %hbfsim_sl_epoch;\n"
               "    .reg .b32 %hbfsim_sl_shift;\n"
               "    .reg .b64 %hbfsim_sl_acc;\n"
               "    .reg .b32 %hbfsim_sl_lword;\n"
               "    .reg .b32 %hbfsim_sl_pages;\n"
               "    .reg .b32 %hbfsim_sl_hits;\n"
               "    .reg .b32 %hbfsim_sl_hitb;\n"
               "    .reg .b32 %hbfsim_sl_onw;\n"
               "    .reg .pred %hbfsim_sl_lreg;\n"
               "    .reg .pred %hbfsim_sl_on;\n"
               "    .reg .b32 %hbfsim_sl_wave;\n"
               "    {\n"
               "    .param .align 8 .b8 %hbfsim_sl_ret[56];\n"
               "    .param .b32 %hbfsim_sl_mode;\n"
               "    .param .b32 %hbfsim_sl_regs;\n"
               "    st.param.b32 [%hbfsim_sl_mode], " + std::to_string(consume_mode) + ";\n"
               "    st.param.b32 [%hbfsim_sl_regs], " + regs + ";\n"
               "    call.uni (%hbfsim_sl_ret), __hbfsim_settle_enter2, (%hbfsim_sl_mode, %hbfsim_sl_regs);\n"
               "    ld.param.b64 %hbfsim_sl_begin, [%hbfsim_sl_ret+0];\n"
               "    ld.param.b64 %hbfsim_sl_span, [%hbfsim_sl_ret+8];\n"
               "    ld.param.b64 %hbfsim_sl_states, [%hbfsim_sl_ret+16];\n"
               "    ld.param.b64 %hbfsim_sl_area, [%hbfsim_sl_ret+24];\n"
               "    ld.param.b32 %hbfsim_sl_epoch, [%hbfsim_sl_ret+32];\n"
               "    ld.param.b32 %hbfsim_sl_shift, [%hbfsim_sl_ret+36];\n"
               "    ld.param.b32 %hbfsim_sl_onw, [%hbfsim_sl_ret+40];\n"
               "    ld.param.b32 %hbfsim_sl_lword, [%hbfsim_sl_ret+44];\n"
               "    ld.param.b32 %hbfsim_sl_wave, [%hbfsim_sl_ret+48];\n"
               "    }\n"
               "    setp.ne.u32 %hbfsim_sl_on, %hbfsim_sl_onw, 0;\n"
               "    mov.b64 %hbfsim_sl_last, -1;\n"
               "    mov.b64 %hbfsim_sl_acc, 0;\n"
               "    mov.b32 %hbfsim_sl_pages, 0;\n"
               "    mov.b32 %hbfsim_sl_hits, 0;\n"
               "    mov.b32 %hbfsim_sl_hitb, 0;\n"
               "    setp.ne.u32 %hbfsim_sl_lreg, 0, 0;\n" + cache_regs;
    }
    return "    // HBFSim FAST settle: page-state view of this launch\n"
           "    .reg .b64 %hbfsim_sl_begin;\n"
           "    .reg .b64 %hbfsim_sl_span;\n"
           "    .reg .b64 %hbfsim_sl_states;\n"
           "    .reg .b64 %hbfsim_sl_area;\n"
           "    .reg .b64 %hbfsim_sl_last;\n"
           "    .reg .b32 %hbfsim_sl_epoch;\n"
           "    .reg .b32 %hbfsim_sl_shift;\n"
           "    .reg .b64 %hbfsim_sl_acc;\n"
           "    .reg .b32 %hbfsim_sl_lword;\n"
           "    .reg .b32 %hbfsim_sl_pages;\n"
           "    .reg .b32 %hbfsim_sl_hits;\n"
           "    .reg .b32 %hbfsim_sl_hitb;\n"
           "    .reg .pred %hbfsim_sl_lreg;\n"
           "    .reg .b32 %hbfsim_sl_wave;\n"
           "    {\n"
           "    .param .align 8 .b8 %hbfsim_sl_ret[48];\n"
           "    .param .b32 %hbfsim_sl_regs;\n"
           "    st.param.b32 [%hbfsim_sl_regs], " + regs + ";\n"
           "    call.uni (%hbfsim_sl_ret), __hbfsim_settle_enter, (%hbfsim_sl_regs);\n"
           "    ld.param.b64 %hbfsim_sl_begin, [%hbfsim_sl_ret+0];\n"
           "    ld.param.b64 %hbfsim_sl_span, [%hbfsim_sl_ret+8];\n"
           "    ld.param.b64 %hbfsim_sl_states, [%hbfsim_sl_ret+16];\n"
           "    ld.param.b64 %hbfsim_sl_area, [%hbfsim_sl_ret+24];\n"
           "    ld.param.b32 %hbfsim_sl_epoch, [%hbfsim_sl_ret+32];\n"
           "    ld.param.b32 %hbfsim_sl_shift, [%hbfsim_sl_ret+36];\n"
           "    ld.param.b32 %hbfsim_sl_lword, [%hbfsim_sl_ret+40];\n"
           "    ld.param.b32 %hbfsim_sl_wave, [%hbfsim_sl_ret+44];\n"
           "    }\n"
           "    mov.b64 %hbfsim_sl_last, -1;\n"
           "    mov.b64 %hbfsim_sl_acc, 0;\n"
           "    mov.b32 %hbfsim_sl_pages, 0;\n"
           "    mov.b32 %hbfsim_sl_hits, 0;\n"
           "    mov.b32 %hbfsim_sl_hitb, 0;\n"
           "    setp.ne.u32 %hbfsim_sl_lreg, 0, 0;\n" + cache_regs;
}

// FAST settle with the consume-point wait (TransformRequest::fast_consume).
// The first touch of a page is claimed as in settle_log; the claiming thread
// then computes the page's modeled ready time, the end of its slot on the
// pool's queue plus the sense latency (arch_pool.hpp, pipelining rule), and
// folds it into the need of the work
// that will consume it: the current (not yet committed) cp.async group, or
// the pending ordinary loads. cp.async.commit_group shifts the per-group
// needs; cp.async.wait_group N waits on %globaltimer until the largest need
// of the groups it completes (all but the N newest); an ordinary load waits
// before the first later instruction that names one of its destination
// registers, or before the next label, branch, barrier, call or return.
// Needs are 32-bit nanoseconds since the thread's start (%hbfsim_cw_t0).
// Nothing waits at the copy or load itself. Zero-injected runs do the same
// bookkeeping and skip the wait (%hbfsim_cw_on false, from
// __hbfsim_settle_enter2). The pool queue word is
// reserved once per warp and copy instruction by the lowest claiming lane.
//
// Computed-stall variant (fast_consume_slack): the same claims and wait
// points, but nothing waits. Each thread keeps a stall register: a page
// claimed at real time t is ready at t + stall + service (the time it would
// have been claimed had the thread waited before), and a wait point reached
// at real time t that would have waited w = need - (t - t0 + stall) > 0 adds
// w to the stall. The exit hands the thread's stall to the settle step,
// which applies max(longest stall x waves, transfer not hidden by the
// kernel's own run time) after the kernel (fast_settle::slack_delay_ns).

// 1 + the largest N of any cp.async.wait_group in the module (1 when none).
std::uint32_t consume_depth(const std::string& ptx)
{
    static const std::regex wait(R"(cp\.async\.wait_group\s+(\d+))");
    std::uint32_t depth = 1;
    for (auto it = std::sregex_iterator(ptx.begin(), ptx.end(), wait);
         it != std::sregex_iterator(); ++it) {
        depth = std::max<std::uint32_t>(depth, std::stoul((*it)[1].str()) + 1);
    }
    return depth;
}

std::string consume_queue(std::uint32_t i)
{
    return "%hbfsim_cw_q" + std::to_string(i);
}

std::string consume_prologue(std::uint32_t depth, bool slack)
{
    std::ostringstream out;
    out << "    // HBFSim FAST consume: per-group needs (" << (slack ? "computed stall" : "wait")
        << ")\n"
        << "    .reg .b64 %hbfsim_cw_t0, %hbfsim_cw_n, %hbfsim_cw_t, %hbfsim_cw_x, %hbfsim_cw_y, %hbfsim_cw_base;\n"
        // Wait targets and the stall are 64-bit ns after %hbfsim_cw_t0: a
        // modeled wait longer than 2^32 ns (about 4.295 s) stays exact.
        << "    .reg .b64 %hbfsim_cw_cur, %hbfsim_cw_ld, %hbfsim_cw_r;\n"
        << "    .reg .b32 %hbfsim_cw_s, "
           "%hbfsim_cw_m, %hbfsim_cw_b, %hbfsim_cw_c, %hbfsim_cw_k, %hbfsim_cw_lo, %hbfsim_cw_hi;\n"
        << "    .reg .b64 %hbfsim_cw_q<" << depth << ">;\n"
        << "    .reg .pred %hbfsim_cw_on, %hbfsim_cw_p, %hbfsim_cw_lead;\n"
        // ordinary loads (settle_log_load): issue time, the instruction's
        // need, and the data dependency of the computed stall's clock
        << "    .reg .b64 %hbfsim_cw_tc, %hbfsim_cw_ln, %hbfsim_cw_dv;\n"
        << "    .reg .b32 %hbfsim_cw_d32, %hbfsim_cw_dx;\n"
        << "    .reg .b16 %hbfsim_cw_d16;\n"
        << "    .reg .pred %hbfsim_cw_dq;\n";
    if (slack) out << "    .reg .b64 %hbfsim_cw_stall;\n";
    if (!slack) {
        // The wait variant's per-page pool transfer (ps, high half of the
        // descriptor's view word) and queue origin (set by the first wait
        // launch in __hbfsim_settle_enter2, before it returns): constant
        // during a launch, loaded once (unbound module: no area, both 0).
        using hbfsim::fast_settle::kConsumeBaseOffset;
        using hbfsim::fast_settle::kConsumeViewOffset;
        out << "    .reg .b64 %hbfsim_cw_vw, %hbfsim_cw_vb;\n"
            << "    mov.b64 %hbfsim_cw_vw, 0;\n"
            << "    mov.b64 %hbfsim_cw_vb, 0;\n"
            << "    {\n"
            << "    .reg .pred %hbfsim_cw_va;\n"
            << "    setp.ne.u64 %hbfsim_cw_va, %hbfsim_sl_area, 0;\n"
            << "    @%hbfsim_cw_va ld.global.u64 %hbfsim_cw_vw, [%hbfsim_sl_area+" << kConsumeViewOffset << "];\n"
            << "    @%hbfsim_cw_va ld.relaxed.gpu.global.u64 %hbfsim_cw_vb, [%hbfsim_sl_area+"
            << kConsumeBaseOffset << "];\n"
            << "    }\n"
            << "    shr.u64 %hbfsim_cw_vw, %hbfsim_cw_vw, 32;\n";
    }
    out << "    mov.pred %hbfsim_cw_on, %hbfsim_sl_on;\n"
        << "    mov.u64 %hbfsim_cw_t0, %globaltimer;\n"
        << "    mov.b64 %hbfsim_cw_cur, 0;\n"
        << "    mov.b64 %hbfsim_cw_ld, 0;\n";
    if (slack) out << "    mov.b64 %hbfsim_cw_stall, 0;\n";
    for (std::uint32_t i = 0; i < depth; ++i) {
        out << "    mov.b64 " << consume_queue(i) << ", 0;\n";
    }
    return out.str();
}

// After a claim (predicate 'claimed' true in the lane that claimed the
// page): fold the page's ready time into 'target'. Every lane that executed
// the claim's exchange runs this (the ballot needs them). 'entry' holds the
// lane's latency-table entry (fast_latency.hpp: 1 << 40 | the page's scaled
// service ns), so each page is ready after its own service, not the pool's.
// Wait variant: the pool queue is kept in picoseconds after the queue base
// (Totals::consume_base_ns), so per-page transfers below 1 ns are not
// rounded up; the lowest claiming lane reserves count x transfer for the
// warp, each claiming lane's slot ends (rank + 1) transfers later.
std::string consume_fold(const std::string& claimed, const std::string& target,
                         const std::string& entry, const std::string& n, bool slack,
                         const std::string& time = {}, const std::string& clock = {}, bool flash = false)
{
    // clock: the claim time of an asynchronous copy when it was read before
    // the fold (flash_claim); empty reads %globaltimer here.
    using hbfsim::fast_settle::kConsumeBaseOffset;
    using hbfsim::fast_settle::kConsumeTailOffset;
    using hbfsim::fast_settle::kConsumeViewOffset;
    std::ostringstream out;
    if (slack && !time.empty()) {
        // Computed stall of an ordinary-load claim (settle_log_load): every
        // lane here claimed; ready at issue time + stall + the page's service.
        out << "    add.u64 %hbfsim_cw_t, " << time << ", %hbfsim_cw_stall;\n"
            << "    and.b64 %hbfsim_cw_x, " << entry << ", 1099511627775;\n"
            << "    add.u64 %hbfsim_cw_t, %hbfsim_cw_t, %hbfsim_cw_x;\n"
            << "    sub.u64 %hbfsim_cw_n, %hbfsim_cw_t, %hbfsim_cw_t0;\n"
            << "    @" << claimed << " max.u64 " << target << ", " << target << ", %hbfsim_cw_n;\n";
        return out.str();
    }
    out << "    activemask.b32 %hbfsim_cw_m;\n";
    if (time.empty()) {
        out << "    vote.sync.ballot.b32 %hbfsim_cw_b, " << claimed << ", %hbfsim_cw_m;\n"
            << "    setp.eq.b32 %hbfsim_cw_p, %hbfsim_cw_b, 0;\n"
            << "    @%hbfsim_cw_p bra $L__hbfsim_cw_nc_" << n << ";\n";
    } else {
        // Only successful claimants reach this fold for an ordinary load.
        out << "    mov.b32 %hbfsim_cw_b, %hbfsim_cw_m;\n";
    }
    out
        // claim time: the issue time of an ordinary load (settle_log_load),
        // else now (the copy is issued right after its log)
        << "    mov.u64 %hbfsim_cw_t, " << (!time.empty() ? time : clock.empty() ? std::string{"%globaltimer"} : clock) << ";\n"
        << "    mov.u64 %hbfsim_cw_n, 0;\n";
    if (slack) {
        out << "    add.u64 %hbfsim_cw_t, %hbfsim_cw_t, %hbfsim_cw_stall;\n";
    } else {
        // per-page pool transfer in ps and the queue origin, loaded once by
        // the consume prologue (%hbfsim_cw_vw, %hbfsim_cw_vb)
        out << "    mov.b64 %hbfsim_cw_y, %hbfsim_cw_vw;\n"
            << "    setp.eq.u64 %hbfsim_cw_p, %hbfsim_cw_y, 0;\n"
            << "    @%hbfsim_cw_p bra $L__hbfsim_cw_lat_" << n << ";\n"
            << "    mov.b64 %hbfsim_cw_base, %hbfsim_cw_vb;\n"
            // Lowest claiming lane reserves count x transfer for the warp.
            << "    neg.s32 %hbfsim_cw_k, %hbfsim_cw_b;\n"
            << "    and.b32 %hbfsim_cw_k, %hbfsim_cw_k, %hbfsim_cw_b;\n"
            << "    bfind.u32 %hbfsim_cw_k, %hbfsim_cw_k;\n"
            << "    mov.u32 %hbfsim_cw_c, %laneid;\n"
            << "    setp.eq.u32 %hbfsim_cw_lead, %hbfsim_cw_c, %hbfsim_cw_k;\n"
            << "    sub.u64 %hbfsim_cw_x, %hbfsim_cw_t, %hbfsim_cw_base;\n"
            << "    mul.lo.u64 %hbfsim_cw_x, %hbfsim_cw_x, 1000;\n"
            << "    popc.b32 %hbfsim_cw_c, %hbfsim_cw_b;\n"
            << "    cvt.u64.u32 %hbfsim_cw_n, %hbfsim_cw_c;\n"
            << "    mul.lo.u64 %hbfsim_cw_n, %hbfsim_cw_n, %hbfsim_cw_y;\n"
            << "    @%hbfsim_cw_lead red.relaxed.gpu.global.max.u64 [%hbfsim_sl_area+"
            << kConsumeTailOffset << "], %hbfsim_cw_x;\n"
            << "    @%hbfsim_cw_lead atom.relaxed.gpu.global.add.u64 %hbfsim_cw_n, [%hbfsim_sl_area+"
            << kConsumeTailOffset << "], %hbfsim_cw_n;\n";
        if (!time.empty()) {
            // A lone claimant already has its slot. When the queue was idle
            // (the slot starts at the claim) the page takes its own service,
            // without rounding. settle_log_load initializes this
            // instruction's target to zero.
            out << "    setp.ne.u32 %hbfsim_cw_p, %hbfsim_cw_c, 1;\n"
                << "    @%hbfsim_cw_p bra $L__hbfsim_cw_multi_" << n << ";\n"
                << "    setp.gt.u64 %hbfsim_cw_p, %hbfsim_cw_n, %hbfsim_cw_x;\n"
                << "    add.u64 %hbfsim_cw_n, %hbfsim_cw_n, %hbfsim_cw_y;\n"
                << "    @%hbfsim_cw_p bra $L__hbfsim_cw_to_ns_" << n << ";\n"
                << "    and.b64 %hbfsim_cw_y, " << entry << ", 1099511627775;\n"
                << "    add.u64 %hbfsim_cw_t, %hbfsim_cw_t, %hbfsim_cw_y;\n"
                << "    sub.u64 " << target << ", %hbfsim_cw_t, %hbfsim_cw_t0;\n"
                << "    bra $L__hbfsim_cw_nc_" << n << ";\n"
                << "$L__hbfsim_cw_multi_" << n << ":\n";
        }
        out << "    mov.b64 {%hbfsim_cw_lo, %hbfsim_cw_hi}, %hbfsim_cw_n;\n"
            << "    shfl.sync.idx.b32 %hbfsim_cw_lo, %hbfsim_cw_lo, %hbfsim_cw_k, 31, %hbfsim_cw_m;\n"
            << "    shfl.sync.idx.b32 %hbfsim_cw_hi, %hbfsim_cw_hi, %hbfsim_cw_k, 31, %hbfsim_cw_m;\n"
            << "    mov.b64 %hbfsim_cw_n, {%hbfsim_cw_lo, %hbfsim_cw_hi};\n"
            // This lane's slot: (rank among the claiming lanes + 1) transfers.
            << "    mov.u32 %hbfsim_cw_c, %lanemask_lt;\n"
            << "    and.b32 %hbfsim_cw_c, %hbfsim_cw_c, %hbfsim_cw_b;\n"
            << "    popc.b32 %hbfsim_cw_c, %hbfsim_cw_c;\n"
            << "    add.u32 %hbfsim_cw_c, %hbfsim_cw_c, 1;\n"
            << "    cvt.u64.u32 %hbfsim_cw_x, %hbfsim_cw_c;\n"
            << "    mad.lo.u64 %hbfsim_cw_n, %hbfsim_cw_x, %hbfsim_cw_y, %hbfsim_cw_n;\n"
            << (time.empty() ? std::string{} : "$L__hbfsim_cw_to_ns_" + n + ":\n")
            // back to %globaltimer ns, rounded up; the page is ready its
            // sense latency (service less its own transfer) after its slot
            // (arch_pool.hpp, pipelining rule). The service of a flash claim
            // already holds its bank's and its bus's queue: that page is only
            // never ready before its slot ends.
            << "    add.u64 %hbfsim_cw_n, %hbfsim_cw_n, 999;\n"
            << "    div.u64 %hbfsim_cw_n, %hbfsim_cw_n, 1000;\n"
            << "    add.u64 %hbfsim_cw_n, %hbfsim_cw_n, %hbfsim_cw_base;\n"
            << (flash ? std::string{}
                      : "    and.b64 %hbfsim_cw_x, " + entry + ", 1099511627775;\n"
                        "    add.u64 %hbfsim_cw_n, %hbfsim_cw_n, %hbfsim_cw_x;\n"
                        "    add.u64 %hbfsim_cw_x, %hbfsim_cw_vw, 999;\n"
                        "    div.u64 %hbfsim_cw_x, %hbfsim_cw_x, 1000;\n"
                        "    sub.u64 %hbfsim_cw_n, %hbfsim_cw_n, %hbfsim_cw_x;\n")
            << "$L__hbfsim_cw_lat_" << n << ":\n";
    }
    out << "    and.b64 %hbfsim_cw_x, " << entry << ", 1099511627775;\n"
        << "    add.u64 %hbfsim_cw_t, %hbfsim_cw_t, %hbfsim_cw_x;\n"
        << "    max.u64 %hbfsim_cw_n, %hbfsim_cw_n, %hbfsim_cw_t;\n"
        << "    sub.u64 %hbfsim_cw_n, %hbfsim_cw_n, %hbfsim_cw_t0;\n"
        << "    @" << claimed << " max.u64 " << target << ", " << target << ", %hbfsim_cw_n;\n"
        << "$L__hbfsim_cw_nc_" << n << ":\n";
    return out.str();
}

// Wait (or, slack, account the wait) until %hbfsim_cw_t0 + %hbfsim_cw_r
// (0 = nothing to wait for).
// used: registers (name, bits) the next instruction reads, of loads still
// pending: the computed stall reads the clock only after their values are
// available (a branch on them; it is never taken while %globaltimer exceeds
// 2^32 ns, since the low 32 bits of the data are compared with the start
// time), so the time the load took is part of the elapsed time.
std::string consume_wait_on(const std::string& n, bool slack,
                            const std::vector<std::pair<std::string, int>>& used = {})
{
    std::ostringstream out;
    out << "    setp.eq.u64 %hbfsim_cw_p, %hbfsim_cw_r, 0;\n"
        << "    @%hbfsim_cw_p bra $L__hbfsim_cw_done_" << n << ";\n";
    if (slack) {
        if (!used.empty()) {
            out << "    mov.b32 %hbfsim_cw_dx, 0;\n";
            for (const auto& [reg, bits] : used) {
                if (bits == 16) {
                    out << "    mov.b16 %hbfsim_cw_d16, " << reg << ";\n"
                        << "    cvt.u32.u16 %hbfsim_cw_d32, %hbfsim_cw_d16;\n";
                } else if (bits == 64) {
                    out << "    mov.b64 %hbfsim_cw_dv, " << reg << ";\n"
                        << "    cvt.u32.u64 %hbfsim_cw_d32, %hbfsim_cw_dv;\n";
                } else {
                    out << "    mov.b32 %hbfsim_cw_d32, " << reg << ";\n";
                }
                out << "    xor.b32 %hbfsim_cw_dx, %hbfsim_cw_dx, %hbfsim_cw_d32;\n";
            }
            out << "    cvt.u64.u32 %hbfsim_cw_dv, %hbfsim_cw_dx;\n"
                << "    setp.eq.u64 %hbfsim_cw_dq, %hbfsim_cw_dv, %hbfsim_cw_t0;\n"
                << "    @%hbfsim_cw_dq bra $L__hbfsim_cw_done_" << n << ";\n";
        }
        out << "    mov.u64 %hbfsim_cw_t, %globaltimer;\n"
            << "    sub.u64 %hbfsim_cw_t, %hbfsim_cw_t, %hbfsim_cw_t0;\n"
            << "    add.u64 %hbfsim_cw_t, %hbfsim_cw_t, %hbfsim_cw_stall;\n"
            << "    mov.b64 %hbfsim_cw_n, %hbfsim_cw_r;\n"
            << "    setp.le.u64 %hbfsim_cw_p, %hbfsim_cw_n, %hbfsim_cw_t;\n"
            << "    @%hbfsim_cw_p bra $L__hbfsim_cw_done_" << n << ";\n"
            << "    sub.u64 %hbfsim_cw_n, %hbfsim_cw_n, %hbfsim_cw_t;\n"
            << "    add.u64 %hbfsim_cw_stall, %hbfsim_cw_stall, %hbfsim_cw_n;\n"
            << "$L__hbfsim_cw_done_" << n << ":\n";
        return out.str();
    }
    out << "    @!%hbfsim_cw_on bra $L__hbfsim_cw_done_" << n << ";\n"
        << "    add.u64 %hbfsim_cw_n, %hbfsim_cw_r, %hbfsim_cw_t0;\n"
        << "$L__hbfsim_cw_spin_" << n << ":\n"
        << "    mov.u64 %hbfsim_cw_t, %globaltimer;\n"
        << "    setp.ge.u64 %hbfsim_cw_p, %hbfsim_cw_t, %hbfsim_cw_n;\n"
        << "    @%hbfsim_cw_p bra $L__hbfsim_cw_done_" << n << ";\n"
        << "    sub.u64 %hbfsim_cw_x, %hbfsim_cw_n, %hbfsim_cw_t;\n"
        << "    shr.u64 %hbfsim_cw_x, %hbfsim_cw_x, 1;\n"
        << "    min.u64 %hbfsim_cw_x, %hbfsim_cw_x, 20000;\n"
        << "    cvt.u32.u64 %hbfsim_cw_s, %hbfsim_cw_x;\n"
        << "    setp.lt.u32 %hbfsim_cw_p, %hbfsim_cw_s, 64;\n"
        << "    @%hbfsim_cw_p bra $L__hbfsim_cw_spin_" << n << ";\n"
        << "    nanosleep.u32 %hbfsim_cw_s;\n"
        << "    bra $L__hbfsim_cw_spin_" << n << ";\n"
        << "$L__hbfsim_cw_done_" << n << ":\n";
    return out.str();
}

std::string consume_commit(std::uint32_t depth, const std::string& n)
{
    std::ostringstream out;
    out << "    // HBFSim FAST consume commit " << n << "\n";
    if (depth == 1) {
        out << "    max.u64 %hbfsim_cw_q0, %hbfsim_cw_q0, %hbfsim_cw_cur;\n";
    } else {
        // The oldest slot holds every group at least depth-1 commits old
        // (any wait_group N <= depth-1 completes all of them together).
        out << "    max.u64 " << consume_queue(depth - 1) << ", " << consume_queue(depth - 1)
            << ", " << consume_queue(depth - 2) << ";\n";
        for (std::uint32_t i = depth - 2; i > 0; --i) {
            out << "    mov.b64 " << consume_queue(i) << ", " << consume_queue(i - 1) << ";\n";
        }
        out << "    mov.b64 %hbfsim_cw_q0, %hbfsim_cw_cur;\n";
    }
    out << "    mov.b64 %hbfsim_cw_cur, 0;\n";
    return out.str();
}

// Before cp.async.wait_group N (all = wait_all: every group and the open one).
std::string consume_wait_group(std::uint32_t depth, std::uint32_t wait_n, bool all,
                               const std::string& n, bool slack)
{
    std::ostringstream out;
    out << "    // HBFSim FAST consume wait " << n << "\n";
    const std::uint32_t first = all ? 0 : wait_n;
    out << "    mov.b64 %hbfsim_cw_r, " << (all ? "%hbfsim_cw_cur" : consume_queue(first)) << ";\n";
    for (std::uint32_t i = all ? 0 : first + 1; i < depth; ++i) {
        out << "    max.u64 %hbfsim_cw_r, %hbfsim_cw_r, " << consume_queue(i) << ";\n";
    }
    for (std::uint32_t i = first; i < depth; ++i) {
        out << "    mov.b64 " << consume_queue(i) << ", 0;\n";
    }
    if (all) out << "    mov.b64 %hbfsim_cw_cur, 0;\n";
    out << consume_wait_on(n, slack);
    return out.str();
}

std::string consume_wait_loads(const std::string& n, bool slack,
                               const std::vector<std::pair<std::string, int>>& used = {})
{
    return "    // HBFSim FAST consume wait " + n + "\n" +
           "    mov.b64 %hbfsim_cw_r, %hbfsim_cw_ld;\n"
           "    mov.b64 %hbfsim_cw_ld, 0;\n" +
           consume_wait_on(n, slack, used);
}

// Bits of a register from the function's .reg declarations ("%r<40>" names
// %r0..%r39; "%x" one register); 0 when unknown or not 16/32/64 bits.
int register_bits(const std::map<std::string, int>& widths, const std::string& reg)
{
    if (const auto it = widths.find(reg); it != widths.end()) return it->second;
    auto prefix = reg;
    while (!prefix.empty() && std::isdigit(static_cast<unsigned char>(prefix.back()))) prefix.pop_back();
    if (prefix.size() != reg.size()) {
        if (const auto it = widths.find(prefix + "<>"); it != widths.end()) return it->second;
    }
    return 0;
}

void note_register_widths(const std::string& line, std::map<std::string, int>& widths)
{
    static const std::regex declaration(R"(^\s*\.reg\s+\.([a-z0-9]+)\s+([^;]+);)");
    static const std::regex name(R"((%[A-Za-z_$][A-Za-z0-9_$]*)\s*(<\s*\d+\s*>)?)");
    std::smatch match;
    if (!std::regex_search(line, match, declaration)) return;
    const auto type = match[1].str();
    int bits = 0;
    if (type == "b16" || type == "u16" || type == "s16" || type == "f16" || type == "bf16") bits = 16;
    else if (type == "b32" || type == "u32" || type == "s32" || type == "f32" || type == "f16x2" ||
             type == "bf16x2") bits = 32;
    else if (type == "b64" || type == "u64" || type == "s64" || type == "f64") bits = 64;
    if (bits == 0) return;
    const auto names = match[2].str();
    for (auto it = std::sregex_iterator(names.begin(), names.end(), name); it != std::sregex_iterator(); ++it) {
        widths[(*it)[1].str() + ((*it)[2].matched ? "<>" : "")] = bits;
    }
}

bool names_register(const std::string& line, const std::string& reg);

// Pending load registers the line reads (or writes): the computed stall's
// data dependency at this consume point.
std::vector<std::pair<std::string, int>> used_pending(const std::string& line,
                                                      const std::set<std::string>& pending,
                                                      const std::map<std::string, int>& widths)
{
    std::vector<std::pair<std::string, int>> used;
    for (const auto& reg : pending) {
        if (!names_register(line, reg)) continue;
        const int bits = register_bits(widths, reg);
        if (bits == 0) return {};
        used.emplace_back(reg, bits);
    }
    return used;
}

// Destination registers of an ordinary load line.
std::vector<std::string> load_destinations(const std::string& line)
{
    static const std::regex destination(R"(\bld\.[^\s]+\s+(\{[^}]*\}|%[A-Za-z0-9_$]+)\s*,)");
    static const std::regex reg(R"(%[A-Za-z0-9_$]+)");
    std::vector<std::string> regs;
    std::smatch match;
    if (std::regex_search(line, match, destination)) {
        const auto text = match[1].str();
        for (auto it = std::sregex_iterator(text.begin(), text.end(), reg);
             it != std::sregex_iterator(); ++it) {
            regs.push_back(it->str());
        }
    }
    return regs;
}

bool names_register(const std::string& line, const std::string& reg)
{
    for (auto at = line.find(reg); at != std::string::npos; at = line.find(reg, at + 1)) {
        const auto after = at + reg.size();
        if (after >= line.size()) return true;
        const char c = line[after];
        if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '$')) return true;
    }
    return false;
}

// A line behind which nothing is known about pending ordinary loads: a label,
// branch, call, barrier, fence or a wait for copies.
bool ends_loads(const std::string& line)
{
    static const std::regex boundary(
        R"(^\s*[$A-Za-z_][A-Za-z0-9_$]*:|(^|[\s;}])(@!?%[A-Za-z0-9_$]+\s+)?(bra|ret|exit|call|bar|barrier|membar|fence|cp\.async\.wait_group|cp\.async\.wait_all)\b)");
    return std::regex_search(line, boundary);
}

// Whether pending ordinary loads must be waited for before this line.
bool consume_flushes(const std::string& line, const std::set<std::string>& pending)
{
    if (ends_loads(line)) return true;
    for (const auto& reg : pending) {
        if (names_register(line, reg)) return true;
    }
    return false;
}

// Reduce an instruction's 64-bit deadline before merging into each lane's
// private state. The member mask excludes lanes that did not issue the access.
std::string share_need(const std::string& issue, const std::string& done,
                       const std::string& target)
{
    std::ostringstream out;
    out << "    setp.ne.u64 %hbfsim_cw_p, %hbfsim_cw_ln, 0;\n"
        << "    vote.sync.any.pred %hbfsim_cw_p, %hbfsim_cw_p, " << issue << ";\n"
        << "    @!%hbfsim_cw_p bra " << done << ";\n"
        << "    mov.b64 {%hbfsim_cw_lo, %hbfsim_cw_hi}, %hbfsim_cw_ln;\n"
        << "    redux.sync.max.u32 %hbfsim_cw_c, %hbfsim_cw_hi, " << issue << ";\n"
        << "    setp.eq.u32 %hbfsim_cw_p, %hbfsim_cw_hi, %hbfsim_cw_c;\n"
        << "    selp.b32 %hbfsim_cw_lo, %hbfsim_cw_lo, 0, %hbfsim_cw_p;\n"
        << "    redux.sync.max.u32 %hbfsim_cw_lo, %hbfsim_cw_lo, " << issue << ";\n"
        << "    mov.b64 %hbfsim_cw_ln, {%hbfsim_cw_lo, %hbfsim_cw_c};\n"
        << "    max.u64 " << target << ", " << target << ", %hbfsim_cw_ln;\n";
    return out.str();
}

// Loads the directory word of page %hbfsim_sl_last into %hbfsim_sldw_<n>
// (0 without a directory). Emitted before the claim's atomic, which would
// hold the load back.
std::string directory_load(const std::string& n)
{
    return "    .reg .b64 %hbfsim_sldw_" + n + ", %hbfsim_slda_" + n + ";\n"
           "    shl.b64 %hbfsim_slda_" + n + ", %hbfsim_sl_last, 3;\n"
           "    add.s64 %hbfsim_slda_" + n + ", %hbfsim_slda_" + n + ", %hbfsim_sl_dir;\n"
           "    mov.b64 %hbfsim_sldw_" + n + ", 0;\n"
           "    @%hbfsim_sl_hasdir ld.relaxed.gpu.global.b64 %hbfsim_sldw_" + n + ", [%hbfsim_slda_" + n + "];\n";
}

// Counts a claimed page for its stack; claimed: the predicate guard, or
// empty when only claiming lanes get here.
std::string stack_count(const std::string& n, const std::string& claimed)
{
    using namespace hbfsim::arch;
    return "    shr.u64 %hbfsim_slda_" + n + ", %hbfsim_sldw_" + n + ", " +
           std::to_string(kDirectoryStackShift) + ";\n"
           "    and.b64 %hbfsim_slda_" + n + ", %hbfsim_slda_" + n + ", 15;\n"
           "    shl.b64 %hbfsim_slda_" + n + ", %hbfsim_slda_" + n + ", 3;\n"
           "    add.s64 %hbfsim_slda_" + n + ", %hbfsim_slda_" + n + ", %hbfsim_sl_stk;\n"
           "    " + claimed + "red.relaxed.gpu.global.add.u64 [%hbfsim_slda_" + n + "], 1;\n";
}

// Calls __hbfsim_settle_cache for page %hbfsim_sl_last. entry: the page's
// latency-table entry; flags: an operand. Results: ce the entry to add, ck
// the kind (fast_settle::CacheClaimKind), d the call's ns (claim_time).
std::string claim_call(const std::string& n, const std::string& entry, const std::string& flags,
                       const std::string& ce, const std::string& ck, const std::string& d)
{
    return "    {\n"
           "    .param .b64 %hbfsim_skp0;\n"
           "    .param .b64 %hbfsim_skp1;\n"
           "    .param .b64 %hbfsim_skp2;\n"
           "    .param .b32 %hbfsim_skp3;\n"
           "    .param .b32 %hbfsim_skp4;\n"
           "    .param .align 8 .b8 %hbfsim_skr[16];\n"
           "    st.param.b64 [%hbfsim_skp0], %hbfsim_sl_area;\n"
           "    st.param.b64 [%hbfsim_skp1], " + entry + ";\n"
           "    st.param.b64 [%hbfsim_skp2], %hbfsim_sldw_" + n + ";\n"
           "    st.param.b32 [%hbfsim_skp4], " + flags + ";\n"
           "    cvt.u32.u64 " + d + ", %hbfsim_sl_last;\n"
           "    st.param.b32 [%hbfsim_skp3], " + d + ";\n"
           "    call (%hbfsim_skr), __hbfsim_settle_cache, (%hbfsim_skp0, %hbfsim_skp1, %hbfsim_skp2, %hbfsim_skp3, %hbfsim_skp4);\n"
           "    ld.param.b64 " + ce + ", [%hbfsim_skr+0];\n"
           "    ld.param.b32 " + ck + ", [%hbfsim_skr+8];\n"
           "    ld.param.b32 " + d + ", [%hbfsim_skr+12];\n"
           "    }\n";
}

// The calls are the simulator's time, not the kernel's. d: the lane's time in
// the call (0 without one). Every lane of 'mask' waits for the slowest call,
// so each takes the largest: into its sum for the settle step's credit, and,
// in the computed-stall variant, out of its clock (its origin moves on), or
// the time of a call would hide part of the stalls. gather: the module
// targets sm_80 or later (redux.sync); otherwise a lane takes its own.
// since: the clock at the load's issue, if the variant read it: the credit
// then leaves out all of the claim, not the call alone.
std::string claim_time(const std::string& n, const std::string& d, const std::string& mask,
                       bool gather, bool slack, const std::string& since = {})
{
    const auto quiet = "$L__hbfsim_sl_quiet_" + n;
    const auto any = "%hbfsim_sly_" + n;
    std::string out = "    .reg .pred " + any + ";\n"
                      "    setp.ne.u32 " + any + ", " + d + ", 0;\n";
    if (gather) out += "    vote.sync.any.pred " + any + ", " + any + ", " + mask + ";\n";
    out += "    @!" + any + " bra " + quiet + ";\n";
    if (gather) out += "    redux.sync.max.u32 " + d + ", " + d + ", " + mask + ";\n";
    if (since.empty()) out += "    add.u32 %hbfsim_sl_cns, %hbfsim_sl_cns, " + d + ";\n";
    if (slack) {
        out += "    cvt.u64.u32 %hbfsim_cw_x, " + d + ";\n"
               "    add.u64 %hbfsim_cw_t0, %hbfsim_cw_t0, %hbfsim_cw_x;\n";
    }
    if (!since.empty()) {
        out += "    mov.u64 %hbfsim_cw_x, %globaltimer;\n"
               "    sub.u64 %hbfsim_cw_x, %hbfsim_cw_x, " + since + ";\n"
               "    cvt.u32.u64 " + d + ", %hbfsim_cw_x;\n"
               "    add.u32 %hbfsim_sl_cns, %hbfsim_sl_cns, " + d + ";\n";
    }
    return out + quiet + ":\n";
}

// A directory word whose page needs nothing but a hit count.
std::string quiet_hit(const std::string& n, const std::string& slow)
{
    const auto bits = std::to_string(hbfsim::arch::kDirectoryQuietHit);
    return "    and.b64 %hbfsim_slda_" + n + ", %hbfsim_sldw_" + n + ", " + bits + ";\n"
           "    setp.ne.u64 " + slow + ", %hbfsim_slda_" + n + ", " + bits + ";\n";
}

// Before a load: if the address lies in the page-state hull and its page
// differs from this thread's last logged page, read the page state; a state
// that is neither this launch's epoch nor "outside every range" is a first
// touch in this launch: count it in the thread's chain, claim the page with
// an exchange, and count the page once (the thread whose exchange saw an
// older value). The page's latency comes from the launch's latency table
// (include/hbfsim/fast_latency.hpp): class = (hull page >> shift) & (classes
// - 1) from the class word the enter call returned; the entry (1 << 40 |
// scaled service ns) is added to the thread's accumulator, which so holds
// its chain and the sum of its first-touch latencies. No call and no wait. Every load whose page is registered
// (the last page's state is remembered in %hbfsim_sl_lreg) also counts one
// in-range access and its bytes, for the request accounting the exit adds.
std::string settle_log(const PtxMemoryOp& op, std::uint64_t id,
                       const std::string& consume_target = {}, bool consume_slack = false,
                       bool l2_track = false, bool refetch = false, bool request_bytes = false,
                       Claims claims = Claims::Plain, bool share_copy = false, bool gather = false,
                       bool flash = false)
{
    const auto n = std::to_string(id);
    const auto peers = "%hbfsim_cw_peers_" + n;
    // Claims::Cached: m, the claim made a pool request (counts as a page); f,
    // its entry carries a latency (miss or in-flight hit; the consume
    // variants fold it). ce: the entry to add.
    const bool cache = claims == Claims::Cached;
    const auto m = "%hbfsim_slm_" + n;
    const auto f = "%hbfsim_slf_" + n;
    const auto ce = "%hbfsim_ske_" + n;
    const auto ck = "%hbfsim_skk_" + n;
    const auto d = "%hbfsim_skd_" + n;
    const auto claimer = "%hbfsim_slp_" + n;
    const auto charged = cache ? m : claimer;
    const auto folded = cache ? f : claimer;
    const bool waits = !consume_target.empty() && !consume_slack;
    // A stack of a striped pool has its own queue in the wait variant; the
    // call below returns the page's service behind it.
    const bool stack_queue = claims == Claims::Striped && waits;
    std::string after;      // after the claim's exchange, claimer set
    std::string fold_time;  // after the claim's need is folded
    if (claims != Claims::Plain) {
        after = "    .reg .b64 " + ce + ";\n"
                "    .reg .b32 " + ck + ", " + d + ";\n"
                "    .reg .pred " + m + ", " + f + ";\n";
    }
    if (claims == Claims::Striped) after += stack_count(n, "@" + claimer + " ");
    if (stack_queue) {
        after += "    mov.b64 " + ce + ", %hbfsim_sle_" + n + ";\n"
                 "    @!" + claimer + " bra $L__hbfsim_sl_queued_" + n + ";\n"
                 "    mov.b32 " + d + ", 2;\n" +
                 claim_call(n, "%hbfsim_sle_" + n, d, ce, ck, d) +
                 "    add.u32 %hbfsim_sl_cns, %hbfsim_sl_cns, " + d + ";\n"
                 "$L__hbfsim_sl_queued_" + n + ":\n";
    }
    if (cache) {
        // The thread whose exchange claimed the page makes the cache access;
        // the others (lanes of its warp on the same page, or threads whose
        // page another warp claimed a moment earlier) only look. No warp
        // collective inside the call: a membermask taken before it need not
        // be the set of lanes that reach a collective after it, and the warp
        // deadlocks.
        const auto known = "$L__hbfsim_sl_known_" + n;
        const auto lanes = "%hbfsim_slg_" + n;
        after += "    .reg .b32 " + lanes + ";\n"
                 "    mov.b64 " + ce + ", 0;\n"
                 "    mov.b32 " + ck + ", 1;\n"
                 "    mov.b32 " + d + ", 0;\n" +
                 quiet_hit(n, m) +
                 "    @!" + m + " bra " + known + ";\n"
                 "    selp.b32 " + d + ", 0, 1, " + claimer + ";\n" +
                 claim_call(n, "%hbfsim_sle_" + n, d, ce, ck, d) +
                 known + ":\n"
                 // The lanes here now, taken anew after the call.
                 "    activemask.b32 " + lanes + ";\n"
                 // the claimer's filled hit: counted per thread, added at the exit
                 "    setp.eq.u32 " + m + ", " + ck + ", 1;\n"
                 "    and.pred " + m + ", " + m + ", " + claimer + ";\n"
                 "    @" + m + " add.u32 %hbfsim_sl_chits, %hbfsim_sl_chits, 1;\n"
                 // kind: 0 miss, 1 hit, 2 in-flight hit, 3 uncached, 4 failed
                 "    setp.ne.u32 " + f + ", " + ck + ", 1;\n"
                 "    and.pred " + f + ", " + f + ", " + claimer + ";\n"
                 "    setp.ne.u32 " + m + ", " + ck + ", 2;\n"
                 "    and.pred " + m + ", " + m + ", " + f + ";\n"
                 "    add.u64 %hbfsim_sl_acc, %hbfsim_sl_acc, " + ce + ";\n";
        fold_time = claim_time(n, d, lanes, gather, !consume_target.empty() && consume_slack);
    }
    const auto rq = "%hbfsim_slq_" + n;   // request bytes (request_bytes)
    const auto rqw = "%hbfsim_slw_" + n;
    const auto a = "%hbfsim_sla_" + n;
    const auto o = "%hbfsim_slo_" + n;
    const auto v = "%hbfsim_slv_" + n;
    const auto p = "%hbfsim_slp_" + n;
    const auto skip = "$L__hbfsim_sl_skip_" + n;
    const auto hit = "$L__hbfsim_sl_hit_" + n;
    const auto c = "%hbfsim_slc_" + n;
    const auto s = "%hbfsim_sls_" + n;
    const auto rfa = "%hbfsim_rfa_" + n;
    const std::string rfchk = "$L__hbfsim_rf_chk_" + n, rfend = "$L__hbfsim_rf_end_" + n;
    const auto e = "%hbfsim_sle_" + n;
    constexpr auto entries_offset =
        offsetof(hbfsim::fast_settle::Area, latency) + hbfsim::fast_latency::kEntriesOffset;
    // A partial cp.async zero-fills its tail without reading it from global memory.
    const auto width = op.source_size.empty() ? std::to_string(op.bytes) : op.source_size;
    const auto line_bytes = op.source_size.starts_with("%")
        ? "    redux.sync.add.u32 " + rq + ", " + width + ", " + rq + ";\n"
        : "    popc.b32 " + rq + ", " + rq + ";\n"
          "    mul.lo.u32 " + rq + ", " + rq + ", " + width + ";\n";
    std::ostringstream out;
    out << "    // HBFSim FAST settle log " << n << "\n";
    if (l2_track) {
        // %hbfsim_l2in: this load reads a registered page (l2_priority).
        out << "    setp.ne.u32 %hbfsim_l2in, 0, 0;\n";
    }
    if (!op.predicate.empty()) {
        out << "    " << negated_predicate(op.predicate) << " bra " << skip << ";\n";
    }
    if (refetch) out << "    .reg .b64 " << rfa << ";\n";
    out << "    .reg .b64 " << a << ";\n"
        << "    .reg .b64 " << o << ";\n"
        << "    .reg .b32 " << v << ";\n"
        << "    .reg .pred " << p << ";\n";
    if (!op.source_size.empty()) {
        // A zero-size asynchronous copy reads no global memory.
        out << "    setp.eq.u32 " << p << ", " << op.source_size << ", 0;\n"
            << "    @" << p << " bra " << skip << ";\n";
    }
    if (op.offset != 0) {
        out << "    add.s64 " << a << ", " << op.base_register << ", " << op.offset << ";\n";
    } else {
        out << "    mov.b64 " << a << ", " << op.base_register << ";\n";
    }
    out << "    sub.s64 " << o << ", " << a << ", %hbfsim_sl_begin;\n"
        << "    setp.ge.u64 " << p << ", " << o << ", %hbfsim_sl_span;\n"
        << "    @" << p << " bra " << skip << ";\n"
        << "    shr.u64 " << o << ", " << o << ", %hbfsim_sl_shift;\n"
        // The predicate, zero-fill and span checks precede this point. Every
        // participating lane, including a repeated page, joins again at hit.
        << (share_copy ? "    .reg .b32 " + peers + ";\n"
                         "    activemask.b32 " + peers + ";\n"
                         "    match.any.sync.b64 " + peers + ", " + o + ", " + peers + ";\n"
                         "    mov.b64 %hbfsim_cw_ln, 0;\n" : std::string{})
        // request_bytes: the bytes this instruction reads from the 128-byte
        // line of this lane's address, summed across lanes on that line.
        << (request_bytes ? "    .reg .b32 " + rq + ";\n"
                            "    .reg .b64 " + rqw + ";\n"
                            "    .reg .b64 " + rqw + "g;\n"
                            "    shr.u64 " + rqw + ", " + a + ", 7;\n"
                            "    activemask.b32 " + rq + ";\n"
                            "    match.any.sync.b64 " + rq + ", " + rqw + ", " + rq + ";\n"
                            + line_bytes
                          : std::string{})
        << "    setp.eq.u64 " << p << ", " << o << ", %hbfsim_sl_last;\n"
        << "    @" << p << " bra " << hit << ";\n"
        << "    mov.b64 %hbfsim_sl_last, " << o << ";\n"
        << (refetch ? "    shl.b64 " + rfa + ", " + o + ", 2;\n" : std::string{})
        << "    shl.b64 " << o << ", " << o << ", " << hbfsim::fast_settle::kPageStateShift << ";\n"
        << "    add.s64 " << o << ", " << o << ", %hbfsim_sl_states;\n"
        << "    add.s64 " << o << ", " << o << ", " << hbfsim::fast_settle::kPageEpochOffset << ";\n"
        << "    ld.relaxed.gpu.global.b32 " << v << ", [" << o << "];\n"
        << "    setp.ne.u32 %hbfsim_sl_lreg, " << v << ", 4294967295;\n"
        << "    setp.eq.u32 " << p << ", " << v << ", %hbfsim_sl_epoch;\n"
        << (refetch ? "    @" + p + " bra " + rfchk + ";\n" : "    @" + p + " bra " + hit + ";\n")
        << "    @!%hbfsim_sl_lreg bra " << (share_copy ? hit : skip) << ";\n"
        << "    .reg .b32 " << c << ";\n"
        << "    .reg .b32 " << s << ";\n"
        << "    .reg .b64 " << e << ";\n"
        << "    cvt.u32.u64 " << c << ", %hbfsim_sl_last;\n"
        << "    bfe.u32 " << s << ", %hbfsim_sl_lword, 8, 8;\n"
        << "    shr.u32 " << c << ", " << c << ", " << s << ";\n"
        << "    and.b32 " << s << ", %hbfsim_sl_lword, 255;\n"
        << "    and.b32 " << c << ", " << c << ", " << s << ";\n"
        << "    bfe.u32 " << s << ", %hbfsim_sl_lword, 16, 1;\n"
        << "    shl.b32 " << s << ", " << s << ", 8;\n"
        << "    add.u32 " << c << ", " << c << ", " << s << ";\n"
        << "    mul.wide.u32 " << e << ", " << c << ", 8;\n"
        << "    add.s64 " << e << ", " << e << ", %hbfsim_sl_area;\n"
        << "    ld.relaxed.gpu.global.b64 " << e << ", [" << e << "+" << entries_offset << "];\n"
        << (cache ? std::string{} : "    add.u64 %hbfsim_sl_acc, %hbfsim_sl_acc, " + e + ";\n")
        << (claims != Claims::Plain ? directory_load(n) : std::string{})
        << "    atom.relaxed.gpu.global.exch.b32 " << v << ", [" << o << "], %hbfsim_sl_epoch;\n"
        << "    setp.ne.u32 " << p << ", " << v << ", %hbfsim_sl_epoch;\n"
        << after
        << "    @" << charged << " add.u32 %hbfsim_sl_pages, %hbfsim_sl_pages, 1;\n"
        // request_bytes: the claim keeps the launch's smallest request size in
        // its slot (fast_settle::request_bytes_word, a maximum).
        << (request_bytes
                ? "    @" + charged + " cvt.u64.u32 " + rqw + ", " + rq + ";\n"
                  "    @" + charged + " mov.u64 " + rqw + "g, 4294967296;\n"
                  "    @" + charged + " sub.u64 " + rqw + ", " + rqw + "g, " + rqw + ";\n"
                  + launch_number(rqw + "g") +
                  "    @" + charged + " and.b64 " + rqw + "g, " + rqw + "g, " +
                      std::to_string(hbfsim::fast_settle::kLaunchSlots - 1) + ";\n"
                  "    @" + charged + " shl.b64 " + rqw + "g, " + rqw + "g, 7;\n"
                  "    @" + charged + " add.s64 " + rqw + "g, " + rqw + "g, %hbfsim_sl_area;\n"
                  "    @" + charged + " red.relaxed.gpu.global.max.u64 [" + rqw + "g+" +
                      std::to_string(offsetof(hbfsim::fast_settle::Area, slots) +
                                     offsetof(hbfsim::fast_settle::LaunchSlot, request_bytes)) +
                      "], " + rqw + ";\n"
                : std::string{})
        << (refetch ? "    add.s64 " + rfa + ", " + rfa + ", %hbfsim_rf_own;\n"
                      "    @" + p + " st.relaxed.gpu.global.u32 [" + rfa + "], %hbfsim_rf_cta;\n"
                    : std::string{})
        << (flash ? flash_claim(p, e, "%hbfsim_sl_last", n, consume_slack, {}) : std::string{})
        << (consume_target.empty() ? std::string{}
                                   : consume_fold(folded, share_copy ? "%hbfsim_cw_ln" : consume_target,
                                                  cache || stack_queue ? ce : e, n, consume_slack, {},
                                                  flash ? "%hbfsim_fl_c_" + n : std::string{}, flash))
        << (flash ? flash_trace(p, e, "%hbfsim_sl_last", n,
                                share_copy ? "%hbfsim_cw_ln" : std::string{}, consume_slack)
                  : std::string{})
        << fold_time
        << hit << ":\n"
        << (share_copy ? share_need(peers, skip + "_account", consume_target) +
                             skip + "_account:\n"
                       : std::string{})
        << (l2_track ? "    mov.pred %hbfsim_l2in, %hbfsim_sl_lreg;\n" : "")
        << "    @%hbfsim_sl_lreg add.u32 %hbfsim_sl_hits, %hbfsim_sl_hits, 1;\n"
        << "    @%hbfsim_sl_lreg add.u32 %hbfsim_sl_hitb, %hbfsim_sl_hitb, " << width << ";\n"
        << skip << ":\n";
    if (refetch) {
        // Page already claimed in this launch: by another block?
        out << "    bra.uni " << rfend << ";\n"
            << rfchk << ":\n"
            << "    .reg .b32 %hbfsim_rfo_" << n << ";\n"
            << "    .reg .pred %hbfsim_rfq_" << n << ";\n"
            << "    add.s64 " << rfa << ", " << rfa << ", %hbfsim_rf_own;\n"
            << "    ld.relaxed.gpu.global.u32 %hbfsim_rfo_" << n << ", [" << rfa << "];\n"
            << "    setp.ne.u32 %hbfsim_rfq_" << n << ", %hbfsim_rfo_" << n << ", %hbfsim_rf_cta;\n"
            << "    or.pred %hbfsim_rf_multi, %hbfsim_rf_multi, %hbfsim_rfq_" << n << ";\n"
            << "    bra.uni " << hit << ";\n"
            << rfend << ":\n";
    }
    return out.str();
}

// The claim of a first touch: one exchange of the page's state per launch.
std::string first_touch_claim(const std::string& o, const std::string& v, const std::string& p,
                              const std::string& skip, const std::string& onhit, const std::string& claim)
{
    std::ostringstream out;
    out
        << "    atom.relaxed.gpu.global.max.u32 " << v << ", [" << o << "], %hbfsim_sl_epoch;\n"
        << "    setp.ne.u32 %hbfsim_sl_lreg, " << v << ", 4294967295;\n"
        << "    setp.eq.u32 " << p << ", " << v << ", %hbfsim_sl_epoch;\n"
        << "    @" << p << " bra " << onhit << ";\n"
        << "    @!%hbfsim_sl_lreg bra " << skip << ";\n"
        << "    setp.gt.u32 " << p << ", " << v << ", %hbfsim_sl_epoch;\n"
        << "    @!" << p << " bra " << claim << ";\n"
        << "    atom.relaxed.gpu.global.exch.b32 " << v << ", [" << o << "], %hbfsim_sl_epoch;\n"
        << "    setp.eq.u32 " << p << ", " << v << ", %hbfsim_sl_epoch;\n"
        << "    @" << p << " bra " << onhit << ";\n";
    return out.str();
}

// The claim of a load whose lines the L2 cache does not keep: the lowest of
// the lanes that read the same line claims it, every time. The state is read
// only to leave out pages that are not registered.
std::string every_read_claim(const std::string& n, const std::string& o, const std::string& v,
                             const std::string& p, const std::string& skip, const std::string& hit)
{
    const auto m = "%hbfsim_slm_" + n, l = "%hbfsim_sll_" + n;
    std::ostringstream out;
    out << "    .reg .b32 " << m << ", " << l << ";\n"
        << "    ld.relaxed.gpu.global.u32 " << v << ", [" << o << "];\n"
        << "    setp.ne.u32 %hbfsim_sl_lreg, " << v << ", 4294967295;\n"
        << "    @!%hbfsim_sl_lreg bra " << skip << ";\n"
        << "    activemask.b32 " << m << ";\n"
        << "    match.any.sync.b64 " << m << ", " << o << ", " << m << ";\n"
        << "    neg.s32 " << l << ", " << m << ";\n"
        << "    and.b32 " << l << ", " << l << ", " << m << ";\n"
        << "    bfind.u32 " << l << ", " << l << ";\n"
        << "    mov.u32 " << m << ", %laneid;\n"
        << "    setp.ne.u32 " << p << ", " << m << ", " << l << ";\n"
        << "    @" << p << " bra " << hit << ";\n"
        << "    mov.b32 " << v << ", 0;\n";
    return out.str();
}

// Ordinary (non-copy) load without an L2 split: the load is issued first and
// its page bookkeeping follows, so the bookkeeping's memory round trips
// overlap the load instead of delaying it (on a dependent chain every load
// waits for the one before, and a log placed before the load added its round
// trips to every hop). The claim is one atomic: atom.max of the launch epoch
// on the page state (0 untouched and older epochs < epoch < kNever, so the
// maximum claims an unclaimed page, leaves a claimed one and never touches a
// page outside every range); a state above the epoch (a later concurrent
// launch, or the epoch wrapped) takes the exchange of settle_log. The
// latency-table entry is loaded before the claim: a pending atomic holds back
// the warp's later loads. Consume variants stamp the claim with the time the
// load was issued (%hbfsim_cw_tc, read before it) and fold its need into the
// instruction's need %hbfsim_cw_ln; after the lanes reconverge every lane of
// the warp takes the largest need of the instruction (its lanes complete
// together on the GPU) into %hbfsim_cw_ld. share: the module targets sm_80 or
// later (redux.sync); otherwise each lane keeps its own need.
std::string settle_log_load(const PtxMemoryOp& op, const std::string& line, std::uint64_t id,
                            bool consume, bool consume_slack, bool share, bool refetch,
                            bool request_bytes, bool serial_hop, Claims claims, bool every_read, bool flash)
{
    const auto n = std::to_string(id);
    // Claims::Cached (only the claiming lanes get here): a quiet hit adds
    // nothing; every other claim calls __hbfsim_settle_cache. ce: the entry
    // to add, m: a hit, then "no pool request".
    const bool cache = claims == Claims::Cached;
    const bool stack_queue = claims == Claims::Striped && consume && !consume_slack;
    const auto m = "%hbfsim_slm_" + n;
    const auto ce = "%hbfsim_ske_" + n;
    const auto ck = "%hbfsim_skk_" + n;
    const auto d = "%hbfsim_skd_" + n;
    const auto pending = "$L__hbfsim_sl_pending_" + n;
    std::string claim_work;
    if (claims == Claims::Striped) claim_work += stack_count(n, {});
    if (stack_queue) {
        claim_work += "    mov.b32 " + d + ", 2;\n" +
                      claim_call(n, "%hbfsim_sle_" + n, d, ce, ck, d) +
                      "    add.u32 %hbfsim_sl_cns, %hbfsim_sl_cns, " + d + ";\n";
    }
    if (cache) {
        const auto slow = "$L__hbfsim_sl_slow_" + n;
        const auto filled = "$L__hbfsim_sl_filled_" + n;
        claim_work += quiet_hit(n, m) +
                      "    @" + m + " bra " + slow + ";\n" +
                      filled + ":\n"
                      "    add.u32 %hbfsim_sl_chits, %hbfsim_sl_chits, 1;\n"
                      "    bra $L__hbfsim_sl_hit_" + n + ";\n" +
                      slow + ":\n"
                      "    mov.b32 " + d + ", 0;\n" +
                      claim_call(n, "%hbfsim_sle_" + n, d, ce, ck, d) +
                      "    setp.eq.u32 " + m + ", " + ck + ", 1;\n"
                      "    @" + m + " bra " + filled + ";\n"
                      "    add.u64 %hbfsim_sl_acc, %hbfsim_sl_acc, " + ce + ";\n"
                      "    setp.eq.u32 " + m + ", " + ck + ", 2;\n"
                      "    @" + m + " bra " + pending + ";\n";
    }
    const auto rq = "%hbfsim_slq_" + n;
    const auto rqw = "%hbfsim_slw_" + n;
    const auto a = "%hbfsim_sla_" + n;
    const auto o = "%hbfsim_slo_" + n;
    const auto v = "%hbfsim_slv_" + n;
    const auto p = "%hbfsim_slp_" + n;
    const auto skip = "$L__hbfsim_sl_skip_" + n;
    const auto hit = "$L__hbfsim_sl_hit_" + n;
    const auto claim = "$L__hbfsim_sl_claim_" + n;
    const auto c = "%hbfsim_slc_" + n;
    const auto s = "%hbfsim_sls_" + n;
    const auto e = "%hbfsim_sle_" + n;
    const auto rfa = "%hbfsim_rfa_" + n;
    const std::string rfchk = "$L__hbfsim_rf_chk_" + n, rfend = "$L__hbfsim_rf_end_" + n;
    const std::string onhit = refetch ? rfchk : hit;
    constexpr auto entries_offset =
        offsetof(hbfsim::fast_settle::Area, latency) + hbfsim::fast_latency::kEntriesOffset;
    std::ostringstream out;
    out << "    // HBFSim FAST settle log " << n << "\n";
    if (refetch) out << "    .reg .b64 " << rfa << ";\n";
    out << "    .reg .b64 " << a << ";\n"
        << "    .reg .b64 " << o << ";\n"
        << "    .reg .b32 " << v << ";\n"
        << "    .reg .pred " << p << ";\n"
        << "    .reg .b32 " << c << ";\n"
        << "    .reg .b32 " << s << ";\n"
        << "    .reg .b64 " << e << ";\n";
    // The address before the load (the load may overwrite its base register).
    if (op.offset != 0) {
        out << "    add.s64 " << a << ", " << op.base_register << ", " << op.offset << ";\n";
    } else {
        out << "    mov.b64 " << a << ", " << op.base_register << ";\n";
    }
    // The first-touch paths below can diverge. Share with the lanes
    // issuing this load, independently of the claimant mask in consume_fold.
    const auto issue = "%hbfsim_cw_issue_" + n;
    const auto done = "$L__hbfsim_cw_sh_" + n;
    if (claims != Claims::Plain) {
        out << "    .reg .b64 " << ce << ";\n"
            << "    .reg .b32 " << ck << ", " << d << ";\n"
            << "    .reg .pred " << m << ";\n"
            << "    mov.b32 " << d << ", 0;\n";
    }
    // Cached: the lanes that issued the load also meet again after the claim.
    // A claiming lane may call for a miss; without the meeting the others
    // run ahead and claim the next pages, and one warp's chain of reads
    // falls apart into several short ones.
    const bool meet = share && (consume || cache);
    if (meet) {
        out << "    .reg .b32 " << issue << ";\n"
            << "    activemask.b32 " << issue << ";\n";
        if (!op.predicate.empty()) {
            out << "    vote.sync.ballot.b32 " << issue << ", " << op.predicate.substr(1)
                << ", " << issue << ";\n";
        }
    }
    if (consume) out << "    mov.u64 %hbfsim_cw_tc, %globaltimer;\n";
    out << line << '\n';
    if (serial_hop) {
        // Check the captured address after issuing the load, using the same
        // active mask as the consume check. Do not delay the dependent read.
        out << "    match.all.sync.b64 %hbfsim_auto_tmp|%hbfsim_auto_equal, "
            << a << ", " << issue << ";\n"
            << "    and.pred %hbfsim_auto_valid, %hbfsim_auto_valid, %hbfsim_auto_equal;\n"
            << "    add.u32 %hbfsim_auto_steps, %hbfsim_auto_steps, 1;\n";
    }
    if (consume) out << "    mov.b64 %hbfsim_cw_ln, 0;\n";
    if (!op.predicate.empty()) {
        out << "    " << negated_predicate(op.predicate) << " bra "
            << (meet ? done : skip) << ";\n";
    }
    out << "    sub.s64 " << o << ", " << a << ", %hbfsim_sl_begin;\n"
        << "    setp.ge.u64 " << p << ", " << o << ", %hbfsim_sl_span;\n"
        << "    @" << p << " bra " << skip << ";\n"
        << "    shr.u64 " << o << ", " << o << ", %hbfsim_sl_shift;\n"
        << (request_bytes ? "    .reg .b32 " + rq + ";\n"
                            "    .reg .b64 " + rqw + ";\n"
                            "    .reg .b64 " + rqw + "g;\n"
                            "    shr.u64 " + rqw + ", " + a + ", 7;\n"
                            "    activemask.b32 " + rq + ";\n"
                            "    match.any.sync.b64 " + rq + ", " + rqw + ", " + rq + ";\n"
                            "    popc.b32 " + rq + ", " + rq + ";\n"
                            "    mul.lo.u32 " + rq + ", " + rq + ", " + std::to_string(op.bytes) + ";\n"
                          : std::string{})
        << (every_read ? std::string{}
                       : "    setp.eq.u64 " + p + ", " + o + ", %hbfsim_sl_last;\n"
                         "    @" + p + " bra " + hit + ";\n")
        << "    mov.b64 %hbfsim_sl_last, " << o << ";\n"
        // the page's latency-table entry (fast_latency.hpp), before the claim
        << "    cvt.u32.u64 " << c << ", %hbfsim_sl_last;\n"
        << "    bfe.u32 " << s << ", %hbfsim_sl_lword, 8, 8;\n"
        << "    shr.u32 " << c << ", " << c << ", " << s << ";\n"
        << "    and.b32 " << s << ", %hbfsim_sl_lword, 255;\n"
        << "    and.b32 " << c << ", " << c << ", " << s << ";\n"
        << "    bfe.u32 " << s << ", %hbfsim_sl_lword, 16, 1;\n"
        << "    shl.b32 " << s << ", " << s << ", 8;\n"
        << "    add.u32 " << c << ", " << c << ", " << s << ";\n"
        << "    mul.wide.u32 " << e << ", " << c << ", 8;\n"
        << "    add.s64 " << e << ", " << e << ", %hbfsim_sl_area;\n"
        << "    ld.relaxed.gpu.global.b64 " << e << ", [" << e << "+" << entries_offset << "];\n"
        << (refetch ? "    shl.b64 " + rfa + ", " + o + ", 2;\n" : std::string{})
        << (claims != Claims::Plain ? directory_load(n) : std::string{})
        << "    shl.b64 " << o << ", " << o << ", " << hbfsim::fast_settle::kPageStateShift << ";\n"
        << "    add.s64 " << o << ", " << o << ", %hbfsim_sl_states;\n"
        << "    add.s64 " << o << ", " << o << ", " << hbfsim::fast_settle::kPageEpochOffset << ";\n"
        << (every_read ? every_read_claim(n, o, v, p, skip, hit) : first_touch_claim(o, v, p, skip, onhit, claim))
        << claim << ":\n"
        << "    setp.ne.u32 " << p << ", " << v << ", %hbfsim_sl_epoch;\n"
        << (refetch ? "    add.s64 " + rfa + ", " + rfa + ", %hbfsim_rf_own;\n"
                      "    st.relaxed.gpu.global.u32 [" + rfa + "], %hbfsim_rf_cta;\n"
                    : std::string{})
        << claim_work
        << (cache ? std::string{} : "    add.u64 %hbfsim_sl_acc, %hbfsim_sl_acc, " + e + ";\n")
        << "    add.u32 %hbfsim_sl_pages, %hbfsim_sl_pages, 1;\n"
        << (request_bytes
                ? "    cvt.u64.u32 " + rqw + ", " + rq + ";\n"
                  "    mov.u64 " + rqw + "g, 4294967296;\n"
                  "    sub.u64 " + rqw + ", " + rqw + "g, " + rqw + ";\n"
                  + launch_number(rqw + "g") +
                  "    and.b64 " + rqw + "g, " + rqw + "g, " +
                      std::to_string(hbfsim::fast_settle::kLaunchSlots - 1) + ";\n"
                  "    shl.b64 " + rqw + "g, " + rqw + "g, 7;\n"
                  "    add.s64 " + rqw + "g, " + rqw + "g, %hbfsim_sl_area;\n"
                  "    red.relaxed.gpu.global.max.u64 [" + rqw + "g+" +
                      std::to_string(offsetof(hbfsim::fast_settle::Area, slots) +
                                     offsetof(hbfsim::fast_settle::LaunchSlot, request_bytes)) +
                      "], " + rqw + ";\n"
                : std::string{})
        << (cache ? pending + ":\n" : std::string{})
        << (flash ? flash_claim(p, e, "%hbfsim_sl_last", n, consume_slack, "%hbfsim_cw_tc") : std::string{})
        << (consume ? consume_fold(p, "%hbfsim_cw_ln", cache || stack_queue ? ce : e, n, consume_slack,
                                   "%hbfsim_cw_tc", {}, flash)
                    : std::string{})
        << (flash ? flash_trace(p, e, "%hbfsim_sl_last", n, consume_slack ? std::string{} : "%hbfsim_cw_ln",
                                consume_slack)
                  : std::string{})
        << hit << ":\n"
        << "    @%hbfsim_sl_lreg add.u32 %hbfsim_sl_hits, %hbfsim_sl_hits, 1;\n"
        << "    @%hbfsim_sl_lreg add.u32 %hbfsim_sl_hitb, %hbfsim_sl_hitb, " << op.bytes << ";\n"
        << skip << ":\n";
    if (refetch) {
        out << "    bra.uni " << rfend << ";\n"
            << rfchk << ":\n"
            << "    .reg .b32 %hbfsim_rfo_" << n << ";\n"
            << "    .reg .pred %hbfsim_rfq_" << n << ";\n"
            << "    add.s64 " << rfa << ", " << rfa << ", %hbfsim_rf_own;\n"
            << "    ld.relaxed.gpu.global.u32 %hbfsim_rfo_" << n << ", [" << rfa << "];\n"
            << "    setp.ne.u32 %hbfsim_rfq_" << n << ", %hbfsim_rfo_" << n << ", %hbfsim_rf_cta;\n"
            << "    or.pred %hbfsim_rf_multi, %hbfsim_rf_multi, %hbfsim_rfq_" << n << ";\n"
            << "    bra.uni " << hit << ";\n"
            << rfend << ":\n";
    }
    if (cache) {
        out << claim_time(n, d, issue, share, consume && consume_slack,
                          consume ? "%hbfsim_cw_tc" : std::string{});
    }
    if (meet && !consume) out << done << ":\n";
    if (consume) {
        if (share) {
            out << "    // HBFSim FAST consume: the lanes of the load share its need\n"
                << share_need(issue, done, "%hbfsim_cw_ld")
                << done << ":\n";
        } else {
            out << "    max.u64 %hbfsim_cw_ld, %hbfsim_cw_ld, %hbfsim_cw_ln;\n";
        }
    }
    return out.str();
}

// Re-fetch option (TransformRequest::fast_refetch): this block's linear
// index + 1, the page-owner array and the launch's "read by two blocks" flag.
std::string refetch_prologue()
{
    using hbfsim::fast_settle::Descriptor;
    return "    // HBFSim FAST: re-fetch option (multi-block pages)\n"
           "    .reg .pred %hbfsim_rf_multi, %hbfsim_rf_unbound, %hbfsim_rf_missing;\n"
           "    .reg .b64 %hbfsim_rf_own;\n"
           "    .reg .b32 %hbfsim_rf_cta, %hbfsim_rf_t, %hbfsim_rf_u;\n"
           "    setp.ne.u32 %hbfsim_rf_multi, 0, 0;\n"
           "    mov.u64 %hbfsim_rf_own, 0;\n"
           "    setp.eq.u64 %hbfsim_rf_unbound, %hbfsim_sl_area, 0;\n"
           "    @!%hbfsim_rf_unbound ld.global.u64 %hbfsim_rf_own, [%hbfsim_sl_area+" +
           std::to_string(offsetof(Descriptor, refetch_owners)) + "];\n"
           "    setp.eq.and.u64 %hbfsim_rf_missing, %hbfsim_rf_own, 0, !%hbfsim_rf_unbound;\n"
           "    @%hbfsim_rf_missing trap;\n"
           "    mov.u32 %hbfsim_rf_t, %ctaid.z;\n"
           "    mov.u32 %hbfsim_rf_u, %nctaid.y;\n"
           "    mov.u32 %hbfsim_rf_cta, %ctaid.y;\n"
           "    mad.lo.u32 %hbfsim_rf_cta, %hbfsim_rf_t, %hbfsim_rf_u, %hbfsim_rf_cta;\n"
           "    mov.u32 %hbfsim_rf_u, %nctaid.x;\n"
           "    mov.u32 %hbfsim_rf_t, %ctaid.x;\n"
           "    mad.lo.u32 %hbfsim_rf_cta, %hbfsim_rf_cta, %hbfsim_rf_u, %hbfsim_rf_t;\n"
           "    add.u32 %hbfsim_rf_cta, %hbfsim_rf_cta, 1;\n";
}

// Before the exit call: a thread that saw a page claimed by another block
// marks the launch's slot.
std::string refetch_exit(const std::string& n)
{
    using hbfsim::fast_settle::Area;
    using hbfsim::fast_settle::LaunchSlot;
    // One lane of the converged group marks the slot (the lowest active).
    return "    {\n"
           "    .reg .b64 %hbfsim_rfx;\n"
           "    .reg .b32 %hbfsim_rfm, %hbfsim_rfl;\n"
           "    .reg .pred %hbfsim_rfp;\n"
           "    activemask.b32 %hbfsim_rfm;\n"
           "    vote.sync.any.pred %hbfsim_rfp, %hbfsim_rf_multi, %hbfsim_rfm;\n"
           "    @!%hbfsim_rfp bra $L__hbfsim_rfx_" + n + ";\n"
           "    neg.s32 %hbfsim_rfl, %hbfsim_rfm;\n"
           "    and.b32 %hbfsim_rfl, %hbfsim_rfl, %hbfsim_rfm;\n"
           "    bfind.u32 %hbfsim_rfl, %hbfsim_rfl;\n"
           "    mov.u32 %hbfsim_rfm, %laneid;\n"
           "    setp.ne.u32 %hbfsim_rfp, %hbfsim_rfm, %hbfsim_rfl;\n"
           "    @%hbfsim_rfp bra $L__hbfsim_rfx_" + n + ";\n"
           + launch_number("%hbfsim_rfx") +
           "    and.b64 %hbfsim_rfx, %hbfsim_rfx, " + std::to_string(hbfsim::fast_settle::kLaunchSlots - 1) + ";\n"
           "    mul.lo.u64 %hbfsim_rfx, %hbfsim_rfx, " + std::to_string(sizeof(LaunchSlot)) + ";\n"
           "    add.s64 %hbfsim_rfx, %hbfsim_rfx, %hbfsim_sl_area;\n"
           "    red.relaxed.gpu.global.or.b64 [%hbfsim_rfx+" +
           std::to_string(offsetof(Area, slots) + offsetof(LaunchSlot, refetch_multi)) + "], 1;\n"
           "$L__hbfsim_rfx_" + n + ":\n"
           "    }\n";
}

// L2 eviction priority (TransformRequest::l2_priority): the policy register
// created once at entry.
std::string l2_policy_prologue(const std::string& priority)
{
    return "    // HBFSim FAST: L2 eviction priority of HBF reads\n"
           "    .reg .b64 %hbfsim_l2pol;\n"
           "    .reg .pred %hbfsim_l2in;\n"
           "    createpolicy.fractional.L2::evict_" + priority + ".b64 %hbfsim_l2pol, 1.0;\n";
}

bool l2_priority_on(const std::string& priority)
{
    return !priority.empty() && priority != "unchanged";
}

// The load or copy can carry .L2::cache_hint: ld.global (not volatile) and,
// when hint_copies (the device allows it), the 16-byte cp.async.
bool l2_hintable(const PtxMemoryOp& op, bool hint_copies)
{
    if (op.kind != AccessKind::Read || op.opcode.find("cache_hint") != std::string::npos) return false;
    if (!op.source_size.empty()) return hint_copies;
    return op.opcode.starts_with("ld.global");
}

// The opcode with .L2::cache_hint: before the prefetch size, vector or type
// suffix of a load (PTX order ...{.level::cache_hint}{.level::prefetch_size}
// {.vec}.type), at the end of a cp.async opcode.
std::string l2_hinted_opcode(const std::string& opcode)
{
    if (opcode.starts_with("cp.async")) return opcode + ".L2::cache_hint";
    static const std::regex suffix(
        R"(\.(?:L2::(?:64|128|256)B|v[248]|[sub](?:8|16|32|64)|f(?:16|16x2|32|64)|bf16(?:x2)?|b(?:8|16|32|64|128))(?:\.|$))");
    std::smatch m;
    if (!std::regex_search(opcode, m, suffix)) return opcode + ".L2::cache_hint";
    const auto at = static_cast<std::size_t>(m.position(0));
    return opcode.substr(0, at) + ".L2::cache_hint" + opcode.substr(at);
}

// The load line split in two: the hinted form for a registered page
// (%hbfsim_l2in, set by its settle log), the original form otherwise; each
// keeps the load's own predicate.
std::string l2_split(const PtxMemoryOp& op, const std::string& line, std::uint64_t id)
{
    std::string body = line;
    if (const auto comment = body.find("//"); comment != std::string::npos) body.erase(comment);
    const auto opcode_at = body.find(op.opcode);
    body = body.substr(opcode_at);
    const auto semicolon = body.rfind(';');
    const auto operands = body.substr(op.opcode.size(), semicolon - op.opcode.size());
    const auto n = std::to_string(id);
    const auto a = "%hbfsim_l2a_" + n, b = "%hbfsim_l2b_" + n;
    std::ostringstream out;
    out << "    .reg .pred " << a << ", " << b << ";\n"
        << "    not.pred " << b << ", %hbfsim_l2in;\n";
    if (op.predicate.empty()) {
        out << "    mov.pred " << a << ", %hbfsim_l2in;\n";
    } else {
        const bool negated = op.predicate.starts_with("@!");
        const auto reg = op.predicate.substr(negated ? 2 : 1);
        std::string own = reg;
        if (negated) {
            own = "%hbfsim_l2c_" + n;
            out << "    .reg .pred " << own << ";\n"
                << "    not.pred " << own << ", " << reg << ";\n";
        }
        out << "    and.pred " << a << ", " << own << ", %hbfsim_l2in;\n"
            << "    and.pred " << b << ", " << own << ", " << b << ";\n";
    }
    out << "    @" << a << " " << l2_hinted_opcode(op.opcode) << operands << ", %hbfsim_l2pol;\n"
        << "    @" << b << " " << op.opcode << operands << ";\n";
    return out.str();
}

// registers: the entry's native register count (0 = unknown), which the
// settling thread uses for the launch's waves.
// drain: code run by the returning threads before the exit call (the
// consume variants wait there for everything still outstanding).
std::string settle_exit(const std::string& predicate, const std::string& opcode,
                        std::uint64_t id, int registers, bool consume = false,
                        bool slack = false, const std::string& drain = {},
                        const std::string& refetch_entry = {}, bool cache = false,
                        bool serial = false, bool automatic = false)
{
    const bool refetch = !refetch_entry.empty();
    const std::uint32_t exit_registers =
        (static_cast<std::uint32_t>(registers > 0 ? registers : 0) &
         hbfsim::fast_settle::kRegistersMask) |
        (slack     ? hbfsim::fast_settle::kSlackExitFlag
         : consume ? hbfsim::fast_settle::kConsumeExitFlag
                   : 0U) |
        (refetch ? hbfsim::fast_settle::kRefetchExitFlag |
                       (hbfsim::fast_settle::refetch_kernel_hash(refetch_entry.c_str()) << 8)
                 : 0U);
    // The accumulator (chain << 40 | latency sum, fast_latency.hpp); the
    // slack variant hands its stall (ns) in the latency bits instead.
    const std::string chain = slack ? "%hbfsim_cw_x" : "%hbfsim_sl_acc";
    const auto n = std::to_string(id);
    const auto keep = "$L__hbfsim_sl_keep_" + n;
    std::ostringstream out;
    if (!predicate.empty()) {
        out << "    " << negated_predicate(predicate) << " bra " << keep << ";\n";
    }
    out << drain;
    if (refetch) out << refetch_exit(n);
    if (slack) {
        // The stall rides in the accumulator's 40 latency bits (about 1,099 s).
        out << "    min.u64 %hbfsim_cw_y, %hbfsim_cw_stall, 1099511627775;\n"
            << "    and.b64 %hbfsim_cw_x, %hbfsim_sl_acc, -1099511627776;\n"
            << "    or.b64 %hbfsim_cw_x, %hbfsim_cw_x, %hbfsim_cw_y;\n";
    }
    if (cache) {
        // the warp's claim-call time for the settle step (fast_settle_cache.hpp)
        out << "    {\n"
            << "    .param .b32 %hbfsim_sl_kc_" << n << ";\n"
            << "    .param .b64 %hbfsim_sl_ka_" << n << ";\n"
            << "    .param .b32 %hbfsim_sl_kw_" << n << ";\n"
            << "    .param .b32 %hbfsim_sl_kh_" << n << ";\n"
            << "    st.param.b32 [%hbfsim_sl_kc_" << n << "], %hbfsim_sl_cns;\n"
            << "    st.param.b64 [%hbfsim_sl_ka_" << n << "], %hbfsim_sl_area;\n"
            << "    st.param.b32 [%hbfsim_sl_kw_" << n << "], %hbfsim_sl_wave;\n"
            << "    st.param.b32 [%hbfsim_sl_kh_" << n << "], %hbfsim_sl_chits;\n"
            << "    call __hbfsim_settle_cache_exit, (%hbfsim_sl_kc_" << n << ", %hbfsim_sl_ka_" << n
            << ", %hbfsim_sl_kw_" << n << ", %hbfsim_sl_kh_" << n << ");\n"
            << "    }\n";
    }
    out << "    { // HBFSim FAST settle exit " << n << "\n"
        << "    .param .b64 %hbfsim_sl_xc_" << n << ";\n"
        << "    .param .b32 %hbfsim_sl_xp_" << n << ";\n"
        << "    .param .b32 %hbfsim_sl_xh_" << n << ";\n"
        << "    .param .b32 %hbfsim_sl_xb_" << n << ";\n"
        << "    .param .b32 %hbfsim_sl_xr_" << n << ";\n"
        << "    .param .b64 %hbfsim_sl_xa_" << n << ";\n"
        << "    .param .b32 %hbfsim_sl_xw_" << n << ";\n"
        << (automatic ? "    .param .b64 %hbfsim_auto_service;\n"
                        "    setp.eq.u32 %hbfsim_auto_equal, %hbfsim_auto_steps, %hbfsim_sl_hits;\n"
                        "    and.pred %hbfsim_auto_valid, %hbfsim_auto_valid, %hbfsim_auto_equal;\n"
                        "    selp.b64 %hbfsim_cw_y, %hbfsim_sl_acc, -1, %hbfsim_auto_valid;\n"
                        "    st.param.b64 [%hbfsim_auto_service], %hbfsim_cw_y;\n" : "")
        << "    st.param.b64 [%hbfsim_sl_xc_" << n << "], " << chain << ";\n"
        << "    st.param.b32 [%hbfsim_sl_xp_" << n << "], %hbfsim_sl_pages;\n"
        << "    st.param.b32 [%hbfsim_sl_xh_" << n << "], %hbfsim_sl_hits;\n"
        << "    st.param.b32 [%hbfsim_sl_xb_" << n << "], %hbfsim_sl_hitb;\n"
        << "    st.param.b32 [%hbfsim_sl_xr_" << n << "], " << exit_registers << ";\n"
        << "    st.param.b64 [%hbfsim_sl_xa_" << n << "], %hbfsim_sl_area;\n"
        << "    st.param.b32 [%hbfsim_sl_xw_" << n << "], %hbfsim_sl_wave;\n"
        << (automatic ? "    call __hbfsim_auto_exit, "
            : serial  ? "    call __hbfsim_serial_exit, "
            : cache   ? "    call __hbfsim_settle_cached_exit, "
                      : "    call __hbfsim_settle_exit, ")
        << "(%hbfsim_sl_xc_" << n << ", %hbfsim_sl_xp_"
        << n << ", %hbfsim_sl_xh_" << n << ", %hbfsim_sl_xb_" << n << ", %hbfsim_sl_xr_"
        << n << ", %hbfsim_sl_xa_" << n << ", %hbfsim_sl_xw_" << n
        << (automatic ? ", %hbfsim_auto_service" : "") << ");\n"
        << "    } // HBFSim FAST settle exit " << n << "\n"
        << "    " << opcode << ";\n";
    if (!predicate.empty()) {
        out << keep << ":\n";
    }
    return out.str();
}

// Entry kernels (selected, not excluded) that hold at least one load the
// settle log handles; only these get the prologue and the exit calls.
std::set<std::string> settle_entries(const TransformRequest& request)
{
    std::set<std::string> entries;
    static const std::regex function_expression(
        R"(\.(entry|func)\s+(?:\([^(){};]*\)\s*)?([A-Za-z0-9_$.]+))");
    std::istringstream input(request.full_ptx);
    std::string line, name;
    bool entry = false;
    int depth = 0;
    while (std::getline(input, line)) {
        std::smatch match;
        if (std::regex_search(line, match, function_expression)) {
            entry = match[1].str() == "entry";
            name = match[2].str();
        }
        if (!name.empty() && depth > 0 && entry &&
            !name.starts_with("__hbfsim_") && !name.starts_with("__bpftime_") &&
            (request.to_patch_kernel.empty() || name == request.to_patch_kernel)) {
            if (const auto op = parse_memory_op(line);
                op && op->kind == AccessKind::Read) {
                entries.insert(name);
            }
        }
        for (const char c : line) {
            if (c == '{') {
                ++depth;
            } else if (c == '}' && --depth == 0) {
                name.clear();
            }
        }
    }
    return entries;
}

}  // namespace

TransformResult transform_ptx(const TransformRequest& request)
{
    if (request.transform_mode=="timing_load_future_v1") {
        if (!timing_future::kUnitComplete)
            throw std::invalid_argument("timing_future_unit_incomplete");
#if defined(HBFSIM_ENABLE_TIMING_FUTURES) && defined(HBFSIM_HAVE_DEVICE_HELPER_PTX)
        const auto masked=masked_ptx_source(request.full_ptx);
        static const std::regex target(R"(^[ \t]*\.target[ \t]+sm_120[ \t]*(?:\n|$))",std::regex::multiline);
        static const std::regex any_target(R"(^[ \t]*\.target\b)",std::regex::multiline);
        if (!std::regex_search(masked,target) ||
            std::distance(std::sregex_iterator(masked.begin(),masked.end(),any_target),std::sregex_iterator{})!=1)
            throw std::invalid_argument("timing_future_target_mismatch");
        auto kernels=request.future_kernels;
        if (kernels.empty()) kernels.push_back(request.to_patch_kernel);
        std::vector<FutureEmission> emissions;
        TransformResult result;
        for (const auto& kernel:kernels) {
            emissions.push_back(emit_timing_futures(request.full_ptx,kernel));
            result.coverage.rewritten_instructions+=emissions.back().allocated_thread_futures;
        }
        std::sort(emissions.begin(),emissions.end(),[](const auto& a,const auto& b) {
            return a.body_span.begin>b.body_span.begin;
        });
        result.output_ptx=request.full_ptx;
        for (const auto& e:emissions)
            result.output_ptx.replace(e.body_span.begin,e.body_span.end-e.body_span.begin,e.body);
        // Use the original validated directive boundary. Generated calls need
        // the actual embedded definitions, not unverified extern prototypes.
        const auto module=parse_module_spanned(request.full_ptx,kernels.front());
        const auto boundary=module.address_size_directive.end;
        result.output_ptx.insert(boundary,"\n"+std::string(kEmbeddedDevicePtx)+"\n");
        result.modified=true;
        return result;
#else
        throw std::invalid_argument("timing_future_helper_unavailable");
#endif
    }
    if (request.transform_mode!="synchronous")
        throw std::invalid_argument("unsupported_transform_mode");
    // The FAST claims live in the entry's registers: loads behind a call come
    // into the entry first.
    if (request.fast_settle) {
        if (auto inlined = inline_loading_functions(request.full_ptx); inlined.calls != 0) {
            auto other = request;
            other.full_ptx = std::move(inlined.ptx);
            auto result = transform_ptx(other);
            result.inlined_calls += inlined.calls;
            return result;
        }
    }
    std::map<std::string, wait::Plan> wait_plans;
    if (request.fast_wait) {
        const auto fallback = [&](const std::string& reason) {
            auto other = request;
            other.fast_wait = false;
            other.fast_consume = true;
            other.fast_consume_slack = request.fast_wait_or_slack;
            auto result = transform_ptx(other);
            if (result.consume_refusal.empty()) result.consume_refusal = reason;
            return result;
        };
        if (request.fast_random_cache) return fallback("wait_random_cache");
        if (request.fast_refetch) return fallback("wait_refetch");
        // Of memory that the L2 cache does not keep, every load is a request
        // of its size. Elsewhere a page is one request.
        if (request.request_bytes && !request.fast_uncached) return fallback("wait_request_bytes");
        if (request.fast_uncached && (request.fast_cache || request.fast_interleaved || request.fast_flash))
            return fallback("wait_uncached_pool");
        if (l2_priority_on(request.l2_priority)) return fallback("wait_l2_priority");
        static const std::regex refused(
            R"(cp\.async\.mbarrier|cp\.async\.bulk|cp\.reduce\.async|@!?%[A-Za-z0-9_$]+\s+cp\.async\.(commit_group|wait_group|wait_all))");
        if (std::regex_search(request.full_ptx, refused)) return fallback("async_copy_completion_without_wait_group");
        if (auto plain = wait::drop_row_labels(request.full_ptx); plain != request.full_ptx) {
            auto other = request;
            other.full_ptx = std::move(plain);
            return transform_ptx(other);
        }
        wait_plans = wait::plan_module(request.full_ptx);
        for (const auto& name : settle_entries(request)) {
            if (const auto& plan = wait_plans[name]; !plan.refusal.empty()) return fallback("wait_" + plan.refusal);
        }
        if (request.fast_block_frequency) {
            // A module for a CUDA 12.8 device keeps its meaning under PTX ISA 9.0.
            static const std::regex version(R"((\.version\s+)(\d+)\.(\d+))"), target(R"(\.target\s+sm_12\d)");
            std::smatch found;
            auto other = request;
            if (!std::regex_search(request.full_ptx, found, version)) {
                other.fast_block_frequency = false;
                return transform_ptx(other);
            }
            if (std::stoi(found[2].str()) < 9) {
                if (std::regex_search(request.full_ptx, target)) {
                    other.full_ptx.replace(found.position(), found.length(), found[1].str() + "9.0");
                } else {
                    other.fast_block_frequency = false;
                }
                return transform_ptx(other);
            }
        }
        if (auto gathered = wait::gather_loads(request.full_ptx); gathered != request.full_ptx) {
            auto other = request;
            other.full_ptx = std::move(gathered);
            return transform_ptx(other);
        }
    }
    std::set<std::string> waits_apart;
    if (request.fast_wait && request.fast_wait_each_load) {
        auto other = request;
        other.fast_wait_each_load = false;
        auto together = transform_ptx(other);
        if (together.waits_apart.empty()) return together;
        waits_apart = std::move(together.waits_apart);
    }
    if (request.fast_consume) {
        // Copies whose completion the pass cannot place a wait at (mbarrier
        // completion, bulk copies, predicated commit/wait): plain settle.
        static const std::regex refused(
            R"(cp\.async\.mbarrier|cp\.async\.bulk|cp\.reduce\.async|@!?%[A-Za-z0-9_$]+\s+cp\.async\.(commit_group|wait_group|wait_all))");
        if (std::regex_search(request.full_ptx, refused)) {
            auto plain = request;
            plain.fast_consume = false;
            plain.fast_consume_slack = false;
            auto result = transform_ptx(plain);
            result.consume_refusal = "async_copy_completion_without_wait_group";
            return result;
        }
    }
    if (request.fast_capacity) {
        // The capacity sequence reads the settle area and is not built for
        // the cached or interleaved claims (fast_settle::plan_page_states
        // refuses capacity ranges on such pools).
        if (!request.fast_settle) {
            throw std::invalid_argument("fast_capacity requires fast_settle");
        }
        if (request.fast_cache || request.fast_interleaved) {
            throw std::invalid_argument("fast_capacity on a cached or interleaved pool");
        }
    }
    bool capacity_used = false;
    TransformResult result{.output_ptx = {}, .coverage = {}, .modified = false};
    TmaTransformResult live;
    std::string tma_kernel = request.to_patch_kernel;
#if defined(HBFSIM_HAVE_DEVICE_HELPER_PTX)
    if (request.full_ptx.find(".bulk.tensor.") != std::string::npos &&
        !request.fast_capacity) {
        try {
            if (tma_kernel.empty()) {
                const auto module = parse_module(request.full_ptx);
                if (module.functions.size() == 1) tma_kernel = module.functions.front().name;
            }
            if (!tma_kernel.empty())
                live = transform_tma(request.full_ptx, tma_kernel, {}, true);
        } catch (const std::exception&) {
            // The ordinary unsupported-operation path reports the parser error.
        }
    }
#endif
    if (live.modified && request.fast_wait) wait_plans = wait::plan_module(live.output_ptx);  // plans go by line
    std::istringstream input(live.modified ? live.output_ptx : request.full_ptx);
    std::ostringstream output;
    std::string line;
    std::string function_name;
    bool excluded = false;
    bool selected = false;
    int brace_depth = 0;
    std::uint64_t scratch_id = 0;
    std::uint64_t prefilter_entries = 0;
    std::string pending_statement;
    bool inside_block_comment = false;
    std::map<std::string, std::string> tma_reasons;
    const char* serial_kernel = std::getenv("HBFSIM_FAST_SERIAL_KERNEL");
    const auto settle_kernels = request.fast_settle
                                    ? settle_entries(request)
                                    : std::set<std::string>{};
    bool settle_function = false;
    bool settle_prologue_done = false;
    const auto settle_registers = request.fast_settle
                                      ? native_entry_registers(request.full_ptx, request.ptxas)
                                      : std::map<std::string, int>{};
    int function_registers = 0;
    const std::uint32_t consume_groups =
        request.fast_consume ? consume_depth(request.full_ptx) : 1;
    std::set<std::string> consume_pending;
    wait::Emitter waiter;
    // .reg widths of the current function (the computed stall's data
    // dependency at a load's first use).
    std::map<std::string, int> register_widths;
    // Ordinary-load needs and claim times are shared by the warp with
    // redux.sync (sm_80+).
    const bool lanes_share = [&] {
        std::smatch target;
        static const std::regex sm(R"(\.target\s+sm_(\d+))");
        return std::regex_search(request.full_ptx, target, sm) &&
               std::stoi(target[1].str()) >= 80;
    }();
    const bool consume_share = request.fast_consume && lanes_share;
    // Threads per SM of the module's target (sm_12x: 1,536; else 2,048) for
    // the consume register cap; the entry's block size from .reqntid.
    const std::uint32_t target_threads_per_sm =
        std::regex_search(request.full_ptx, std::regex(R"(\.target\s+sm_12[0-9])")) ? 1536 : 2048;
    std::uint32_t entry_block_threads = 0;
    bool entry_has_limit = false;
    bool entry_is_tight = false;
    const bool l2_on = request.fast_settle && l2_priority_on(request.l2_priority) &&
                       !request.fast_capacity;
    // cp.async with .L2::cache_hint is an illegal instruction on sm_12x GPUs
    // (measured on sm_120a): the device the module runs on decides, not its
    // .target (fast_impl::copy_hint_note); copies keep their original form
    // unless the device is known and allows the hint.
    const char* copy_note = hbfsim::fast_impl::copy_hint_note(request.device_compute_capability);
    const bool hint_copies = *copy_note == '\0';
    if (l2_on && !hint_copies && std::regex_search(request.full_ptx, std::regex(R"(cp\.async\.)"))) {
        result.l2_priority_copy_note = copy_note;
    }
    static const std::regex function_expression(
        R"(\.(?:entry|func)\s+(?:\([^(){};]*\)\s*)?([A-Za-z0-9_$.]+))");

    const auto loops = request.fast_auto_serial && request.fast_consume_slack && consume_share &&
                       !request.fast_refetch && !request.fast_cache && !request.fast_interleaved &&
                       !request.fast_capacity && !request.fast_flash && !l2_on
                           ? serial_loop::find(request.full_ptx)
                           : std::map<std::string, std::set<std::size_t>>{};
    std::ostringstream serial_tags;
    std::size_t source_line = 0;
    bool automatic = false;
    while (std::getline(input, line)) {
        ++source_line;
        std::smatch function_match;
        if (std::regex_search(line, function_match, function_expression)) {
            function_name = function_match[1].str();
            excluded = function_name.starts_with("__hbfsim_") ||
                       function_name.starts_with("__bpftime_");
            selected = request.to_patch_kernel.empty() ||
                       function_name == request.to_patch_kernel;
            if (excluded) {
                ++result.coverage.excluded_functions;
            }
            settle_function = function_match[0].str().starts_with(".entry") &&
                              settle_kernels.contains(function_name);
            automatic = selected && !excluded && settle_function && loops.contains(function_name);
            if (automatic) {
                result.auto_serial = true;
                serial_tags << ".visible .global .u32 __hbfsim_auto_serial_" << function_name << " = 1;\n";
            }
            settle_prologue_done = false;
            entry_block_threads = 0;
            entry_has_limit = false;
            entry_is_tight = false;
            const auto found = settle_registers.find(function_name);
            function_registers = found != settle_registers.end() ? found->second : 0;
        }

        const bool inside_function = !function_name.empty() && brace_depth > 0;
        if (!function_match.empty()) register_widths.clear();
        if (inside_function) note_register_widths(line, register_widths);
        if (inside_function && selected && !excluded) {
            if (pending_statement.empty() && settle_function && request.fast_wait) {
                static const std::regex commit(R"(^\s*cp\.async\.commit_group\s*;)");
                static const std::regex group(R"(^\s*cp\.async\.wait_group\s+(\d+)\s*;)");
                static const std::regex every(R"(^\s*cp\.async\.wait_all\s*;)");
                waiter.at_line(source_line);
                if (wait::ends_block(line)) output << waiter.close_block(++scratch_id);
                static const std::regex way(R"(^\s*(@\S+\s+)?(?:bra(?:\.uni)?\s+([$A-Za-z_][\w$]*)\s*;|([$A-Za-z_][\w$]*):)\s*$)");
                std::smatch forward;
                const bool carries = wait_plans[function_name].forward.contains(source_line) && std::regex_search(line, forward, way);
                if (carries && !waiter.loaded().empty()) result.waits_apart.insert(function_name);
                if (carries && waits_apart.contains(function_name)) {
                    output << waiter.carry(++scratch_id);
                    if (forward[3].matched) waiter.join(forward[3]);
                    else waiter.branch_to(forward[2], !forward[1].matched);
                } else if (std::set<std::string> used; !waiter.loaded().empty() && [&] {
                               const auto& scopes = wait_plans[function_name].scopes;
                               if (const auto scope = scopes.find(source_line); scope != scopes.end()) {
                                   if (scope->second.ends) return true;
                                   for (const auto& reg : waiter.loaded())
                                       if (scope->second.registers.contains(reg)) used.insert(reg);
                                   return !used.empty();
                               }
                               if (!consume_flushes(line, waiter.loaded())) return false;
                               if (ends_loads(line)) return true;
                               for (const auto& reg : waiter.loaded())
                                   if (names_register(line, reg)) used.insert(reg);
                               return true;
                           }()) {
                    auto& n = result.load_waits;
                    const std::size_t looped = wait_plans[function_name].loops.contains(source_line) ? 1 : 0;
                    if (used.empty()) {
                        ++n.boundaries;
                        n.boundaries_in_loop += looped;
                    } else {
                        const std::size_t part = waiter.needs_part(used) ? 1 : 0;
                        if (part != 0) result.waits_apart.insert(function_name);
                        ++n.uses;
                        n.uses_in_loop += looped;
                        n.early += part;
                        n.early_in_loop += part * looped;
                    }
                    output << waiter.settle_loads(++scratch_id, used);
                }
                std::smatch match;
                if (std::regex_search(line, commit)) {
                    output << waiter.commit(line, ++scratch_id);
                    continue;
                }
                if (std::regex_search(line, match, group)) {
                    output << waiter.wait_group(line, std::stoul(match[1].str()), false, ++scratch_id);
                    continue;
                }
                if (std::regex_search(line, every)) {
                    output << waiter.wait_group(line, 0, true, ++scratch_id);
                    continue;
                }
                std::string predicate, opcode;
                if (return_statement(line, predicate, opcode)) {
                    const auto keep = "$L__hbfsim_w_keep_" + std::to_string(++scratch_id);
                    if (!predicate.empty()) output << "    " << negated_predicate(predicate) << " bra " << keep << ";\n";
                    output << waiter.leave(++scratch_id);
                    if (request.fast_capacity) output << capacity::retire(++scratch_id);
                    output << "    " << opcode << ";\n";
                    if (!predicate.empty()) output << keep << ":\n";
                    continue;
                }
                if (const auto operation = parse_memory_op(line); operation && operation->kind == AccessKind::Read) {
                    std::string native = line;
                    // A capacity range has no bytes at its addresses to read ahead.
                    const auto stream_at = [&](const wait::Plan& plan, std::size_t number) {
                        const auto at = plan.streams.find(number);
                        auto stream = at == plan.streams.end() ? wait::Plan::Stream{} : at->second;
                        if (request.fast_capacity) stream.bytes = 0;
                        return stream;
                    };
                    if (request.fast_capacity) {
                        const auto translation = capacity::translate(*operation, ++scratch_id);
                        output << translation.code;
                        native = replace_address(*operation, translation.address);
                        capacity_used = true;
                    }
                    const auto destinations = load_destinations(line);
                    output << (operation->opcode.starts_with("cp.async")
                                   ? waiter.copy(*operation, native, wait_plans[function_name].loops.contains(source_line), ++scratch_id)
                                   : waiter.load(*operation, native, destinations,
                                                 wait_plans[function_name].loops.contains(source_line), ++scratch_id,
                                                 stream_at(wait_plans[function_name], source_line),
                                                 destinations.empty() ? 0 : register_bits(register_widths, destinations.front())));
                    ++result.coverage.rewritten_instructions;
                    result.modified = true;
                    continue;
                }
            } else if (pending_statement.empty() && settle_function) {
                if (request.fast_consume) {
                    static const std::regex commit(R"(^\s*cp\.async\.commit_group\s*;)");
                    static const std::regex wait(R"(^\s*cp\.async\.wait_group\s+(\d+)\s*;)");
                    static const std::regex wait_all(R"(^\s*cp\.async\.wait_all\s*;)");
                    static const std::regex refused(
                        R"(cp\.async\.mbarrier|cp\.async\.bulk|cp\.reduce\.async|^\s*@!?%[A-Za-z0-9_$]+\s+cp\.async\.(commit_group|wait_group|wait_all))");
                    if (std::regex_search(line, refused)) {
                        throw std::runtime_error(
                            "fast consume: unsupported asynchronous-copy completion in " +
                            function_name + ": " + line);
                    }
                    if (!consume_pending.empty() && consume_flushes(line, consume_pending)) {
                        output << consume_wait_loads(
                            std::to_string(++scratch_id), request.fast_consume_slack,
                            request.fast_consume_slack
                                ? used_pending(line, consume_pending, register_widths)
                                : std::vector<std::pair<std::string, int>>{});
                        consume_pending.clear();
                    }
                    std::smatch wait_match;
                    if (std::regex_search(line, commit)) {
                        output << consume_commit(consume_groups, std::to_string(++scratch_id));
                        output << line << '\n';
                        continue;
                    }
                    // The computed stall is accounted after the wait
                    // instruction (the clock is read once the copies have
                    // landed: the time they took is part of the elapsed
                    // time); the consume-point wait waits before it.
                    if (std::regex_search(line, wait_match, wait)) {
                        if (request.fast_consume_slack) output << line << '\n';
                        output << consume_wait_group(consume_groups,
                                                     std::stoul(wait_match[1].str()), false,
                                                     std::to_string(++scratch_id),
                                                     request.fast_consume_slack);
                        if (!request.fast_consume_slack) output << line << '\n';
                        continue;
                    }
                    if (std::regex_search(line, wait_all)) {
                        if (request.fast_consume_slack) output << line << '\n';
                        output << consume_wait_group(consume_groups, 0, true,
                                                     std::to_string(++scratch_id),
                                                     request.fast_consume_slack);
                        if (!request.fast_consume_slack) output << line << '\n';
                        continue;
                    }
                }
                std::string return_predicate, return_opcode;
                if (return_statement(line, return_predicate, return_opcode)) {
                    // A block does not retire with copies or loads in flight:
                    // the returning threads wait for everything outstanding.
                    auto drain = request.fast_consume
                                     ? consume_wait_group(consume_groups, 0, true,
                                                          std::to_string(++scratch_id),
                                                          request.fast_consume_slack)
                                     : std::string{};
                    if (request.fast_capacity) drain += capacity::retire(++scratch_id);
                    output << settle_exit(return_predicate, return_opcode,
                                          ++scratch_id, function_registers,
                                          request.fast_consume, request.fast_consume_slack,
                                          drain, request.fast_refetch ? function_name : std::string{},
                                          request.fast_cache,
                                          !request.fast_consume && !request.fast_refetch &&
                                          !request.fast_cache && !request.fast_interleaved &&
                                          serial_kernel && function_name == serial_kernel, automatic);
                    continue;
                }
                if (const auto operation = parse_memory_op(line); operation) {
                    const bool copy = !operation->source_size.empty() ||
                                      operation->opcode.starts_with("cp.async");
                    const bool hint = l2_on && l2_hintable(*operation, hint_copies);
                    const bool serial_hop = automatic && loops.at(function_name).contains(source_line);
                    if (automatic && !serial_hop && operation->kind == AccessKind::Read)
                        output << "    mov.pred %hbfsim_auto_valid, 0;\n";
                    // FAST capacity: the load reads the frame of its page;
                    // the settle log below keeps the logical address.
                    std::string load_line = line;
                    if (request.fast_capacity && operation->kind == AccessKind::Read) {
                        const auto translation = capacity::translate(*operation, ++scratch_id);
                        output << translation.code;
                        load_line = replace_address(*operation, translation.address);
                        capacity_used = true;
                    }
                    const auto claims = claims_of(request);
                    if (operation->kind == AccessKind::Read && !copy && !hint) {
                        // Ordinary load: issued before its bookkeeping.
                        output << settle_log_load(*operation, load_line, ++scratch_id, request.fast_consume,
                                                  request.fast_consume_slack, lanes_share,
                                                  request.fast_refetch, request.request_bytes, serial_hop,
                                                  claims, request.fast_every_read,
                                                  request.fast_flash && request.fast_consume);
                        ++result.coverage.rewritten_instructions;
                        result.modified = true;
                        if (request.fast_consume) {
                            for (const auto& reg : load_destinations(line)) consume_pending.insert(reg);
                        }
                        continue;
                    }
                    if (operation->kind == AccessKind::Read) {
                        output << settle_log(*operation, ++scratch_id,
                                             !request.fast_consume ? std::string{}
                                             : copy               ? std::string{"%hbfsim_cw_cur"}
                                                                  : std::string{"%hbfsim_cw_ld"},
                                             request.fast_consume_slack, hint, request.fast_refetch,
                                             request.request_bytes, claims,
                                             copy && consume_share && !request.fast_consume_slack,
                                             lanes_share, request.fast_flash && request.fast_consume);
                        ++result.coverage.rewritten_instructions;
                        result.modified = true;
                    }
                    // Stores are not modeled in settle mode.
                    if (hint) {
                        output << l2_split(*operation, line, ++scratch_id);
                        ++(copy ? result.l2_priority_copies : result.l2_priority_loads);
                    } else {
                        output << load_line << '\n';
                    }
                    if (request.fast_consume && operation->kind == AccessKind::Read && !copy) {
                        for (const auto& reg : load_destinations(line)) consume_pending.insert(reg);
                    }
                    continue;
                }
            }
            if (pending_statement.empty() && request.fast_settle) {
                // Settle mode models loads only: a store anywhere is left as
                // it is (not called through the helper, not reported).
                if (const auto operation = parse_memory_op(line);
                    operation && operation->kind == AccessKind::Write) {
                    output << line << '\n';
                    continue;
                }
            }
            if (pending_statement.empty()) {
                if (const auto operation = parse_memory_op(line); operation) {
                const auto id = ++scratch_id;
                const auto address = "%hbfsim_addr_" + std::to_string(id);
                const auto status = "%hbfsim_status_" + std::to_string(id);
                const auto fault = "%hbfsim_fault_" + std::to_string(id);
                const bool predicated = !operation->predicate.empty();
                const auto skip_label = "$L__hbfsim_skip_" +
                                        std::to_string(id);
                if (predicated) {
                    const auto predicate_register =
                        operation->predicate.starts_with("@!")
                            ? "@" + operation->predicate.substr(2)
                            : "@!" + operation->predicate.substr(1);
                    output << "    " << predicate_register << " bra "
                           << skip_label << ";\n";
                }
                output << "    .reg .b64 " << address << ";\n";
                output << "    .reg .b32 " << status << ";\n";
                output << "    .reg .pred " << fault << ";\n";
                output << "    mov.b64 " << address << ", "
                       << operation->base_register << ";\n";
                if (operation->offset != 0) {
                    output << "    add.s64 " << address
                           << ", " << address << ", " << operation->offset
                           << ";\n";
                }
                const bool asynchronous = !operation->source_size.empty();
                const auto copy_label = "$L__hbfsim_copy_" + std::to_string(id);
                if (asynchronous) {
                    // A zero-size lane reads no global memory: it skips the
                    // charge but still executes the original copy, which
                    // zero-fills, so the address is set before this branch.
                    // Any size other than 0 or 16 is not modeled and traps.
                    output << "    setp.eq.u32 " << fault << ", "
                           << operation->source_size << ", 0;\n";
                    output << "    @" << fault << " bra " << copy_label << ";\n";
                    output << "    setp.ne.u32 " << fault << ", "
                           << operation->source_size << ", 16;\n";
                    output << "    @" << fault << " trap;\n";
                }
                // FAST-path pre-filter (include/hbfsim/fast_prefilter.hpp):
                // skip the call when this launch has already marked the
                // access's cell; otherwise call and, if the helper allows it,
                // mark the cell after the call returned. Every early exit of
                // the check falls through to the call.
                const bool prefilter = request.fast_prefilter;
                const auto pf = [&](const char* name) {
                    return "%hbfsim_pf" + std::string{name} + "_" +
                           std::to_string(id);
                };
                const auto pf_call = "$L__hbfsim_pfcall_" + std::to_string(id);
                const auto pf_done = "$L__hbfsim_pfdone_" + std::to_string(id);
                const bool hoisted = prefilter && request.fast_prefilter_hoist;
                const auto pf_epoch = hoisted ? std::string{"%hbfsim_pfk_e"} : pf("e");
                if (hoisted) {
                    for (const char* name : {"x", "w", "v"}) {
                        output << "    .reg .b64 " << pf(name) << ";\n";
                    }
                    output << "    .reg .b32 " << pf("r") << ";\n";
                    output << "    .reg .pred " << pf("q") << ";\n";
                    output << "    .reg .pred " << pf("m") << ";\n";
                    output << "    setp.ne.u64 " << pf("m") << ", " << address
                           << ", " << address << ";\n";
                    output << "    @!%hbfsim_pfk_on bra " << pf_call << ";\n";
                    output << "    sub.u64 " << pf("x") << ", " << address
                           << ", %hbfsim_pfk_lo;\n";
                    output << "    shr.u64 " << pf("x") << ", " << pf("x")
                           << ", %hbfsim_pfk_sh;\n";
                    output << "    setp.lt.u64 " << pf("q") << ", " << pf("x")
                           << ", %hbfsim_pfk_n;\n";
                    output << "    add.u64 " << pf("w") << ", %hbfsim_pfk_d, "
                           << hbfsim::fast_prefilter::kOobEpochOffset << ";\n";
                    output << "    @" << pf("q") << " mad.lo.u64 " << pf("w") << ", "
                           << pf("x") << ", 8, %hbfsim_pfk_d;\n";
                    output << "    @" << pf("q") << " add.u64 " << pf("w") << ", "
                           << pf("w") << ", "
                           << hbfsim::fast_prefilter::kDescriptorBytes << ";\n";
                    output << "    ld.global.u64 " << pf("v") << ", [" << pf("w") << "];\n";
                    output << "    setp.eq.u64 " << pf("q") << ", " << pf("v")
                           << ", %hbfsim_pfk_e;\n";
                    output << "    @" << pf("q") << " bra " << pf_done << ";\n";
                    output << "    setp.ne.u64 " << pf("m") << ", " << pf("v") << ", "
                           << hbfsim::fast_prefilter::kCellNever << ";\n";
                    output << pf_call << ":\n";
                } else if (prefilter) {
                    for (const char* name : {"s", "g", "c", "d", "l", "n", "x", "w", "e", "v"}) {
                        output << "    .reg .b64 " << pf(name) << ";\n";
                    }
                    output << "    .reg .b32 " << pf("h") << ";\n";
                    output << "    .reg .b32 " << pf("r") << ";\n";
                    output << "    .reg .pred " << pf("q") << ";\n";
                    output << "    .reg .pred " << pf("m") << ";\n";
                    // m: this lane may mark its cell after the call. False
                    // on every path that does not reach the cell load.
                    output << "    setp.ne.u64 " << pf("m") << ", " << address
                           << ", " << address << ";\n";
                    output << "    ld.global.u64 " << pf("s")
                           << ", [__hbfsim_device_state_cache+16];\n";
                    output << "    setp.eq.u64 " << pf("q") << ", " << pf("s") << ", 0;\n";
                    output << "    @" << pf("q") << " bra " << pf_call << ";\n";
                    output << "    ld.global.u64 " << pf("g")
                           << ", [__hbfsim_device_state_cache+8];\n";
                    output << "    ld.global.u64 " << pf("c")
                           << ", [__hbfsim_control_generation];\n";
                    output << "    setp.ne.u64 " << pf("q") << ", " << pf("g") << ", "
                           << pf("c") << ";\n";
                    output << "    @" << pf("q") << " bra " << pf_call << ";\n";
                    output << "    ld.global.u64 " << pf("d") << ", [" << pf("s") << "+"
                           << hbfsim::fast_prefilter::kStatePrefilterAddressOffset
                           << "];\n";
                    output << "    setp.eq.u64 " << pf("q") << ", " << pf("d") << ", 0;\n";
                    output << "    @" << pf("q") << " bra " << pf_call << ";\n";
                    output << "    ld.global.v2.u64 {" << pf("l") << ", " << pf("n")
                           << "}, [" << pf("d") << "+"
                           << hbfsim::fast_prefilter::kLoOffset << "];\n";
                    output << "    ld.global.u32 " << pf("h") << ", [" << pf("d") << "+"
                           << hbfsim::fast_prefilter::kShiftOffset << "];\n";
                    output << "    sub.u64 " << pf("x") << ", " << address << ", "
                           << pf("l") << ";\n";
                    output << "    shr.u64 " << pf("x") << ", " << pf("x") << ", "
                           << pf("h") << ";\n";
                    output << "    setp.lt.u64 " << pf("q") << ", " << pf("x") << ", "
                           << pf("n") << ";\n";
                    output << "    add.u64 " << pf("w") << ", " << pf("d") << ", "
                           << hbfsim::fast_prefilter::kOobEpochOffset << ";\n";
                    output << "    @" << pf("q") << " mad.lo.u64 " << pf("w") << ", "
                           << pf("x") << ", 8, " << pf("d") << ";\n";
                    output << "    @" << pf("q") << " add.u64 " << pf("w") << ", "
                           << pf("w") << ", "
                           << hbfsim::fast_prefilter::kDescriptorBytes << ";\n";
                    output << launch_number(pf("e"));
                    output << "    add.u64 " << pf("e") << ", " << pf("e") << ", 1;\n";
                    output << "    ld.global.u64 " << pf("v") << ", [" << pf("w") << "];\n";
                    output << "    setp.eq.u64 " << pf("q") << ", " << pf("v") << ", "
                           << pf("e") << ";\n";
                    output << "    @" << pf("q") << " bra " << pf_done << ";\n";
                    output << "    setp.ne.u64 " << pf("m") << ", " << pf("v") << ", "
                           << hbfsim::fast_prefilter::kCellNever << ";\n";
                    output << pf_call << ":\n";
                }
                output << "    { // HBFSim call sequence " << id << "\n";
                output << "    .param .b64 %hbfsim_param_addr_" << id << ";\n";
                output << "    .param .b32 %hbfsim_param_bytes_" << id << ";\n";
                output << "    .param .b32 %hbfsim_param_kind_" << id << ";\n";
                output << "    .param .align 8 .b8 %hbfsim_ret_" << id
                       << "[16];\n";
                output << "    st.param.b64 "
                       << "[%hbfsim_param_addr_" << id << "], " << address
                       << ";\n";
                output << "    st.param.b32 "
                       << "[%hbfsim_param_bytes_" << id << "], "
                       << operation->bytes << ";\n";
                output << "    st.param.b32 "
                       << "[%hbfsim_param_kind_" << id << "], "
                       << static_cast<std::uint32_t>(operation->kind) << ";\n";
                // Lanes may diverge on the copy size, so the asynchronous
                // form cannot promise a uniform call either.
                output << "    call"
                       << ((predicated || asynchronous || prefilter) ? "" : ".uni")
                       << " (%hbfsim_ret_" << id
                       << "), __hbfsim_resolve, (%hbfsim_param_addr_" << id
                       << ", %hbfsim_param_bytes_" << id
                       << ", %hbfsim_param_kind_" << id << ");\n";
                output << "    ld.param.b64 " << address
                       << ", [%hbfsim_ret_" << id << "+0];\n";
                output << "    ld.param.b32 " << status
                       << ", [%hbfsim_ret_" << id << "+8];\n";
                if (prefilter) {
                    output << "    ld.param.b32 " << pf("r") << ", [%hbfsim_ret_"
                           << id << "+12];\n";
                }
                output << "    } // HBFSim call sequence " << id << "\n";
                output << "    setp.ne.u32 " << fault << ", " << status
                       << ", 1;\n";
                output << "    { // HBFSim fault sequence " << id << "\n";
                output << "    .param .b32 %hbfsim_fault_status_" << id
                       << ";\n";
                output << "    st.param.b32 [%hbfsim_fault_status_" << id
                       << "], " << status << ";\n";
                output << "    @" << fault << " call __hbfsim_fault, "
                       << "(%hbfsim_fault_status_" << id << ");\n";
                output << "    } // HBFSim fault sequence " << id << "\n";
                if (prefilter) {
                    output << "    setp.eq.and.u32 " << pf("m") << ", " << pf("r") << ", "
                           << hbfsim::fast_prefilter::kMarkAllowed << ", " << pf("m")
                           << ";\n";
                    output << "    setp.eq.and.u32 " << pf("m") << ", " << status
                           << ", 1, " << pf("m") << ";\n";
                    output << "    @" << pf("m") << " st.global.u64 [" << pf("w") << "], "
                           << pf_epoch << ";\n";
                    output << pf_done << ":\n";
                }
                if (asynchronous) {
                    output << copy_label << ":\n";
                }
                if (predicated) {
                    output << skip_label << ":\n";
                }
                output << replace_address(*operation, address) << '\n';
                ++result.coverage.rewritten_instructions;
                result.modified = true;
                continue;
                }
            }
            // Accumulate physical lines into one logical statement before
            // scanning, so a statement split across lines is seen whole.
            pending_statement = joined_statement(
                pending_statement, line, inside_block_comment);
            if (statement_is_open(pending_statement)) {
                output << line << '\n';
                continue;
            }
            // Count per access, not per line. One physical line may carry
            // several statements, and the scan's regex is anchored to the end
            // of what it is given, so handing it the whole line matches once
            // and swallows the rest. Splitting on semicolons first means a
            // line holding both a load and a store reports both. A manifest
            // that says "one unsupported instruction" when two accesses were
            // skipped understates the coverage gap by half.
            //
            // A semicolon inside an inline-asm string would split wrongly, but
            // the scan matches inline asm as unsupported in its own right, so
            // such a statement is still reported; only its opcode text would
            // be truncated.
            for (std::size_t begin = 0; begin < pending_statement.size();) {
                const auto end = pending_statement.find(';', begin);
                const auto stop = end == std::string::npos
                                      ? pending_statement.size()
                                      : end + 1;
                const auto piece =
                    pending_statement.substr(begin, stop - begin);
                begin = stop;
                if (piece.find_first_not_of(" \t") == std::string::npos) {
                    continue;
                }
                std::string opcode;
                if (tma_statement(piece, opcode)) {
                    result.coverage.tensor_map = true;
                    if (live.modified && function_name == tma_kernel) {
                        ++result.coverage.rewritten_instructions;
                        result.modified = true;
                        continue;
                    }
                    auto status = tma_reasons.find(function_name);
                    if (status == tma_reasons.end()) {
                        status = tma_reasons
                                     .emplace(function_name,
                                              tma_status(request.full_ptx,
                                                         function_name))
                                     .first;
                    }
                    ++result.coverage.unsupported_instructions;
                    result.coverage.unsupported_opcodes.push_back(
                        opcode + " [" + status->second + "]");
                } else if (unsupported_memory_instruction(piece, opcode)) {
                    // These CTA-only accesses publish the TMA service deadline.
                    if (live.modified && (opcode == "st.release.cta.shared::cta.u64" ||
                                          opcode == "ld.acquire.cta.shared::cta.u64") &&
                        piece.find("[__hbfsim_tma_deadline]") != std::string::npos) continue;
                    ++result.coverage.unsupported_instructions;
                    result.coverage.unsupported_opcodes.push_back(opcode);
                }
            }
            pending_statement.clear();
        }

        if (settle_function && !settle_prologue_done && brace_depth == 0) {
            static const std::regex bounded(R"(^\s*\.(?:maxnreg|minnctapersm)\s)");
            entry_has_limit |= std::regex_search(line, bounded);
            // A bound on the block size (.maxntid) alone does not limit the
            // registers: the blocks an SM holds follow from the native count.
            static const std::regex reqntid(R"(^\s*\.(?:req|max)ntid\s+(\d+)(?:\s*,\s*(\d+))?(?:\s*,\s*(\d+))?)");
            std::smatch threads;
            if (std::regex_search(line, threads, reqntid)) {
                entry_block_threads = static_cast<std::uint32_t>(std::stoul(threads[1].str()));
                for (int i = 2; i <= 3; ++i) {
                    if (threads[i].matched) {
                        entry_block_threads *= static_cast<std::uint32_t>(std::stoul(threads[i].str()));
                    }
                }
            }
            if (line.find('{') != std::string::npos) {
                // Keep a register-limited kernel's blocks per SM (the
                // consume bookkeeping needs about 20 more registers).
                const auto native = static_cast<std::uint32_t>(std::max(function_registers, 0));
                auto cap = request.fast_consume || request.fast_wait ? hbfsim::fast_settle::consume_register_cap(
                    native, entry_block_threads, target_threads_per_sm) : 0U;
                const bool no_shared = request.fast_wait && request.full_ptx.find(".shared") == std::string::npos;
                if (!cap && ((request.fast_consume && !request.fast_consume_slack) || request.fast_wait) &&
                    (no_shared || (request.triton_shared_bytes && function_name == request.to_patch_kernel)) &&
                    std::regex_search(request.full_ptx, std::regex(R"(\.target\s+sm_120a?\b)"))) {
                    cap = hbfsim::fast_settle::wait_register_cap_sm120(
                        native, entry_block_threads, no_shared ? 1U : request.triton_shared_bytes);
                }
                // With no launch bound a native entry using <=64 registers
                // can run 1,024 threads. Preserve that launch on SMs with
                // 65,536 registers even if bookkeeping pushes the JIT over 64.
                // One using <=40 has room for all 1,536 threads of such an SM
                // whatever its block size: the in-kernel wait keeps them
                // resident, since a block that waits holds its place.
                if (!entry_has_limit && native > 0 && native <= 64 &&
                    (entry_block_threads == 0 || entry_block_threads == 1024)) {
                    cap = request.fast_wait && entry_block_threads == 0 && native <= 40 ? 40 : 64;
                }
                // The kernel leaves the claims of a cached pool, or of several
                // stacks, few registers.
                if (request.fast_wait && (request.fast_cache || request.fast_interleaved) && !entry_has_limit) {
                    const auto roomier = hbfsim::fast_settle::roomier_register_cap(cap, native, entry_block_threads);
                    entry_is_tight = roomier != cap;
                    cap = roomier;
                }
                if (cap != 0 && !entry_has_limit) {
                    output << ".maxnreg " << cap << '\n';
                }
            }
        }
        if (request.fast_wait && settle_function && settle_prologue_done && brace_depth == 1 &&
            line.find('}') != std::string::npos && line.find('{') == std::string::npos) {
            output << waiter.finish();
        }
        output << line << '\n';
        const int depth_before = brace_depth;
        for (const char character : line) {
            if (character == '{') {
                ++brace_depth;
            } else if (character == '}') {
                --brace_depth;
                if (brace_depth == 0) {
                    function_name.clear();
                    settle_function = false;
                }
            }
        }
        if (settle_function && !settle_prologue_done && depth_before == 0 &&
            brace_depth > 0) {
            if (request.fast_wait) {
                waiter = wait::Emitter(wait_plans[function_name],
                                       {.page_shift = request.fast_page_shift,
                                        .count_accesses = request.fast_access_count,
                                        // Kernels built for a cached pool serve
                                        // every placement of an HBF pool.
                                        .stacks = request.fast_interleaved || request.fast_cache,
                                        .native = request.fast_native && request.fast_interleaved && !request.fast_cache,
                                        .cache = request.fast_cache,
                                        .flash = request.fast_flash,
                                        .reads = request.fast_uncached,
                                        .banks = request.fast_banks && !request.fast_flash && !request.fast_uncached,
                                        .shared_link = request.fast_shared_link || request.fast_cache,
                                        .frequency = request.fast_block_frequency,
                                        .exposed_copies = request.fast_wait_exposed_copies,
                                        .each_load = waits_apart.contains(function_name),
                                        // More of them cost short launches more
                                        // than they save the long ones.
                                        .keep = entry_is_tight ? 32U : 0U});
                output << waiter.prologue();
                if (request.fast_capacity) {
                    output << "    .reg .b64 %hbfsim_sl_area;\n"
                              "    ld.const.u64 %hbfsim_sl_area, [__hbfsim_wait_view+"
                           << offsetof(hbfsim::fast_settle::WaitView, area) << "];\n"
                           << capacity::prologue(++scratch_id);
                }
            } else {
            output << settle_prologue(!request.fast_consume ? 0 : request.fast_consume_slack ? 2 : 1,
                                      function_registers, claims_of(request));
            if (request.fast_capacity) {
                output << capacity::prologue(++scratch_id);
            }
            if (l2_on) {
                output << l2_policy_prologue(request.l2_priority);
            }
            if (request.fast_refetch) {
                output << refetch_prologue();
            }
            if (request.fast_consume) {
                output << consume_prologue(consume_groups, request.fast_consume_slack);
                consume_pending.clear();
            }
            if (automatic) {
                output << "    .reg .pred %hbfsim_auto_valid, %hbfsim_auto_equal;\n"
                          "    .reg .b32 %hbfsim_auto_steps, %hbfsim_auto_tmp;\n"
                          "    mov.u32 %hbfsim_auto_steps, 0;\n"
                          "    mov.pred %hbfsim_auto_valid, 1;\n";
            }
            }
            settle_prologue_done = true;
        }
        // Hoisted pre-filter: the launch constants of the check, loaded once
        // when the body of a function the pass rewrites opens. A module whose
        // helper has not run yet (state cache empty), a stale cache, or no
        // pre-filter descriptor leave %hbfsim_pfk_on false: every site calls.
        if (request.fast_prefilter && request.fast_prefilter_hoist &&
            depth_before == 0 && brace_depth > 0 && !function_name.empty() &&
            selected && !excluded) {
            const auto off = "$L__hbfsim_pfk_off_" + std::to_string(++prefilter_entries);
            output << "    .reg .b64 %hbfsim_pfk_s, %hbfsim_pfk_g, %hbfsim_pfk_c, "
                      "%hbfsim_pfk_d, %hbfsim_pfk_lo, %hbfsim_pfk_n, %hbfsim_pfk_e;\n";
            output << "    .reg .b32 %hbfsim_pfk_sh;\n";
            output << "    .reg .pred %hbfsim_pfk_on, %hbfsim_pfk_q;\n";
            output << "    mov.u64 %hbfsim_pfk_d, 0;\n";
            output << "    mov.u64 %hbfsim_pfk_lo, 0;\n";
            output << "    mov.u64 %hbfsim_pfk_n, 0;\n";
            output << "    mov.u32 %hbfsim_pfk_sh, 0;\n";
            output << "    ld.global.u64 %hbfsim_pfk_s, [__hbfsim_device_state_cache+16];\n";
            output << "    setp.eq.u64 %hbfsim_pfk_q, %hbfsim_pfk_s, 0;\n";
            output << "    @%hbfsim_pfk_q bra " << off << ";\n";
            output << "    ld.global.u64 %hbfsim_pfk_g, [__hbfsim_device_state_cache+8];\n";
            output << "    ld.global.u64 %hbfsim_pfk_c, [__hbfsim_control_generation];\n";
            output << "    setp.ne.u64 %hbfsim_pfk_q, %hbfsim_pfk_g, %hbfsim_pfk_c;\n";
            output << "    @%hbfsim_pfk_q bra " << off << ";\n";
            output << "    ld.global.u64 %hbfsim_pfk_d, [%hbfsim_pfk_s+"
                   << hbfsim::fast_prefilter::kStatePrefilterAddressOffset << "];\n";
            output << "    setp.eq.u64 %hbfsim_pfk_q, %hbfsim_pfk_d, 0;\n";
            output << "    @%hbfsim_pfk_q bra " << off << ";\n";
            output << "    ld.global.v2.u64 {%hbfsim_pfk_lo, %hbfsim_pfk_n}, [%hbfsim_pfk_d+"
                   << hbfsim::fast_prefilter::kLoOffset << "];\n";
            output << "    ld.global.u32 %hbfsim_pfk_sh, [%hbfsim_pfk_d+"
                   << hbfsim::fast_prefilter::kShiftOffset << "];\n";
            output << off << ":\n";
            output << "    setp.ne.u64 %hbfsim_pfk_on, %hbfsim_pfk_d, 0;\n";
            output << launch_number("%hbfsim_pfk_e");
            output << "    add.u64 %hbfsim_pfk_e, %hbfsim_pfk_e, 1;\n";
        }
    }
    // Linkage directives can precede .entry on a separate line. Emit
    // independent declarations only after the entire original module.
    if (result.auto_serial) output << serial_tags.str();
    if (result.modified && request.fast_settle) {
        result.wait_mode = request.fast_wait            ? "wait"
                           : !request.fast_consume      ? ""
                           : request.fast_consume_slack ? "slack"
                                                        : "consume";
    }
    result.output_ptx = output.str();
    if (request.fast_wait && request.fast_block_frequency) {
        result.output_ptx = wait::mark_frequencies(result.output_ptx, wait_plans);
    }
    if (result.modified) {
        append_device_helper(result.output_ptx,
                             request.trusted_existing_helper, live.modified);
        if (capacity_used) {
            capacity::insert_miss_function(result.output_ptx);
        }
    }
    return result;
}

std::string embedded_device_helper_sha256()
{
    const auto helper=embedded_device_helper();
    const auto hash = sha256(helper);
    std::ostringstream out;out<<std::hex<<std::setfill('0');
    for (auto byte:hash) out<<std::setw(2)<<static_cast<unsigned>(byte);
    return out.str();
}

std::string_view embedded_device_helper()
{
#if defined(HBFSIM_HAVE_DEVICE_HELPER_PTX)
    return kEmbeddedDevicePtx;
#else
    return {};
#endif
}

}  // namespace hbfsim::ptx