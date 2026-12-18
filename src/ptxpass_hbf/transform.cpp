#include "transform.hpp"

#include "ptx_memory_op.hpp"
#include "ptx_source.hpp"
#include "tma_transform.hpp"
#include <hbfsim/fast_prefilter.hpp>
#include <hbfsim/timing_future_abi.hpp>
#if defined(HBFSIM_ENABLE_TIMING_FUTURES)
#include "future_transform.hpp"
#endif
#include <openssl/sha.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <unistd.h>
#include <vector>
#include <iomanip>
#include <map>

#if defined(HBFSIM_HAVE_DEVICE_HELPER_PTX)
#include "hbf_device_ptx.hpp"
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

// Why a kernel's tensor copies cannot be modeled yet, in the form appended to
// the reported opcode. transform_tma validates and rewrites them, but its
// output calls __hbfsim_tma_* / __hbfsim_tensormap_* device helpers that the
// embedded device helper does not define yet, so the rewrite is never
// spliced into the module and the original instruction is kept.
std::string tma_status(const std::string& ptx, const std::string& kernel)
{
    try {
        const auto result = transform_tma(ptx, kernel);
        if (!result.rejection_reason.empty()) {
            return "tma_rejected:" + result.rejection_reason;
        }
        if (!result.modified) {
            return "tma_not_recognised";
        }
        return "tma_device_helpers_pending";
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

void append_device_helper(std::string& ptx, bool trusted_existing_helper)
{
    const bool marker = defines_device_helper_marker(ptx);
    const bool resolver = defines_function(ptx, "__hbfsim_resolve");
    const bool fault = defines_function(ptx, "__hbfsim_fault");
    if (marker || resolver || fault) {
#if defined(HBFSIM_HAVE_DEVICE_HELPER_PTX)
        const bool exact_helper =
            trusted_existing_helper && marker && resolver && fault &&
            ptx.find(kEmbeddedDevicePtx) != std::string::npos;
        if (exact_helper) {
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
    helper.append(kEmbeddedDevicePtx);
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
    unsigned char digest[SHA256_DIGEST_LENGTH];
    SHA256(reinterpret_cast<const unsigned char*>(ptx.data()), ptx.size(), digest);
    const std::string key(reinterpret_cast<const char*>(digest), sizeof(digest));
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

std::string settle_prologue()
{
    return "    // HBFSim FAST settle: page-state view of this launch\n"
           "    .reg .b64 %hbfsim_sl_begin;\n"
           "    .reg .b64 %hbfsim_sl_span;\n"
           "    .reg .b64 %hbfsim_sl_states;\n"
           "    .reg .b64 %hbfsim_sl_area;\n"
           "    .reg .b64 %hbfsim_sl_last;\n"
           "    .reg .b32 %hbfsim_sl_epoch;\n"
           "    .reg .b32 %hbfsim_sl_shift;\n"
           "    .reg .b32 %hbfsim_sl_chain;\n"
           "    .reg .b32 %hbfsim_sl_pages;\n"
           "    .reg .b32 %hbfsim_sl_hits;\n"
           "    .reg .b32 %hbfsim_sl_hitb;\n"
           "    .reg .pred %hbfsim_sl_lreg;\n"
           "    {\n"
           "    .param .align 8 .b8 %hbfsim_sl_ret[40];\n"
           "    call.uni (%hbfsim_sl_ret), __hbfsim_settle_enter, ();\n"
           "    ld.param.b64 %hbfsim_sl_begin, [%hbfsim_sl_ret+0];\n"
           "    ld.param.b64 %hbfsim_sl_span, [%hbfsim_sl_ret+8];\n"
           "    ld.param.b64 %hbfsim_sl_states, [%hbfsim_sl_ret+16];\n"
           "    ld.param.b64 %hbfsim_sl_area, [%hbfsim_sl_ret+24];\n"
           "    ld.param.b32 %hbfsim_sl_epoch, [%hbfsim_sl_ret+32];\n"
           "    ld.param.b32 %hbfsim_sl_shift, [%hbfsim_sl_ret+36];\n"
           "    }\n"
           "    mov.b64 %hbfsim_sl_last, -1;\n"
           "    mov.b32 %hbfsim_sl_chain, 0;\n"
           "    mov.b32 %hbfsim_sl_pages, 0;\n"
           "    mov.b32 %hbfsim_sl_hits, 0;\n"
           "    mov.b32 %hbfsim_sl_hitb, 0;\n"
           "    setp.ne.u32 %hbfsim_sl_lreg, 0, 0;\n";
}

// Before a load: if the address lies in the page-state hull and its page
// differs from this thread's last logged page, read the page state; a state
// that is neither this launch's epoch nor "outside every range" is a first
// touch in this launch: count it in the thread's chain, claim the page with
// an exchange, and count the page once (the thread whose exchange saw an
// older value). No call and no wait. Every load whose page is registered
// (the last page's state is remembered in %hbfsim_sl_lreg) also counts one
// in-range access and its bytes, for the request accounting the exit adds.
std::string settle_log(const PtxMemoryOp& op, std::uint64_t id)
{
    const auto n = std::to_string(id);
    const auto a = "%hbfsim_sla_" + n;
    const auto o = "%hbfsim_slo_" + n;
    const auto v = "%hbfsim_slv_" + n;
    const auto p = "%hbfsim_slp_" + n;
    const auto skip = "$L__hbfsim_sl_skip_" + n;
    const auto hit = "$L__hbfsim_sl_hit_" + n;
    std::ostringstream out;
    out << "    // HBFSim FAST settle log " << n << "\n";
    if (!op.predicate.empty()) {
        out << "    " << negated_predicate(op.predicate) << " bra " << skip << ";\n";
    }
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
        << "    setp.eq.u64 " << p << ", " << o << ", %hbfsim_sl_last;\n"
        << "    @" << p << " bra " << hit << ";\n"
        << "    mov.b64 %hbfsim_sl_last, " << o << ";\n"
        << "    shl.b64 " << o << ", " << o << ", 2;\n"
        << "    add.s64 " << o << ", " << o << ", %hbfsim_sl_states;\n"
        << "    ld.relaxed.gpu.global.b32 " << v << ", [" << o << "];\n"
        << "    setp.ne.u32 %hbfsim_sl_lreg, " << v << ", 4294967295;\n"
        << "    setp.eq.u32 " << p << ", " << v << ", %hbfsim_sl_epoch;\n"
        << "    @" << p << " bra " << hit << ";\n"
        << "    @!%hbfsim_sl_lreg bra " << skip << ";\n"
        << "    add.u32 %hbfsim_sl_chain, %hbfsim_sl_chain, 1;\n"
        << "    atom.relaxed.gpu.global.exch.b32 " << v << ", [" << o << "], %hbfsim_sl_epoch;\n"
        << "    setp.ne.u32 " << p << ", " << v << ", %hbfsim_sl_epoch;\n"
        << "    @" << p << " add.u32 %hbfsim_sl_pages, %hbfsim_sl_pages, 1;\n"
        << hit << ":\n"
        << "    @%hbfsim_sl_lreg add.u32 %hbfsim_sl_hits, %hbfsim_sl_hits, 1;\n"
        << "    @%hbfsim_sl_lreg add.u32 %hbfsim_sl_hitb, %hbfsim_sl_hitb, " << op.bytes << ";\n"
        << skip << ":\n";
    return out.str();
}

// registers: the entry's native register count (0 = unknown), which the
// settling thread uses for the launch's waves.
std::string settle_exit(const std::string& predicate, const std::string& opcode,
                        std::uint64_t id, int registers)
{
    const auto n = std::to_string(id);
    const auto keep = "$L__hbfsim_sl_keep_" + n;
    std::ostringstream out;
    if (!predicate.empty()) {
        out << "    " << negated_predicate(predicate) << " bra " << keep << ";\n";
    }
    out << "    { // HBFSim FAST settle exit " << n << "\n"
        << "    .param .b32 %hbfsim_sl_xc_" << n << ";\n"
        << "    .param .b32 %hbfsim_sl_xp_" << n << ";\n"
        << "    .param .b32 %hbfsim_sl_xh_" << n << ";\n"
        << "    .param .b32 %hbfsim_sl_xb_" << n << ";\n"
        << "    .param .b32 %hbfsim_sl_xr_" << n << ";\n"
        << "    .param .b64 %hbfsim_sl_xa_" << n << ";\n"
        << "    st.param.b32 [%hbfsim_sl_xc_" << n << "], %hbfsim_sl_chain;\n"
        << "    st.param.b32 [%hbfsim_sl_xp_" << n << "], %hbfsim_sl_pages;\n"
        << "    st.param.b32 [%hbfsim_sl_xh_" << n << "], %hbfsim_sl_hits;\n"
        << "    st.param.b32 [%hbfsim_sl_xb_" << n << "], %hbfsim_sl_hitb;\n"
        << "    st.param.b32 [%hbfsim_sl_xr_" << n << "], " << (registers > 0 ? registers : 0) << ";\n"
        << "    st.param.b64 [%hbfsim_sl_xa_" << n << "], %hbfsim_sl_area;\n"
        << "    call __hbfsim_settle_exit, (%hbfsim_sl_xc_" << n << ", %hbfsim_sl_xp_"
        << n << ", %hbfsim_sl_xh_" << n << ", %hbfsim_sl_xb_" << n << ", %hbfsim_sl_xr_"
        << n << ", %hbfsim_sl_xa_" << n << ");\n"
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
    TransformResult result{.output_ptx = {}, .coverage = {}, .modified = false};
    std::istringstream input(request.full_ptx);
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
    const auto settle_kernels = request.fast_settle
                                    ? settle_entries(request)
                                    : std::set<std::string>{};
    bool settle_function = false;
    bool settle_prologue_done = false;
    const auto settle_registers = request.fast_settle
                                      ? native_entry_registers(request.full_ptx, request.ptxas)
                                      : std::map<std::string, int>{};
    int function_registers = 0;
    static const std::regex function_expression(
        R"(\.(?:entry|func)\s+(?:\([^(){};]*\)\s*)?([A-Za-z0-9_$.]+))");

    while (std::getline(input, line)) {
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
            settle_prologue_done = false;
            const auto found = settle_registers.find(function_name);
            function_registers = found != settle_registers.end() ? found->second : 0;
        }

        const bool inside_function = !function_name.empty() && brace_depth > 0;
        if (inside_function && selected && !excluded) {
            if (pending_statement.empty() && settle_function) {
                std::string return_predicate, return_opcode;
                if (return_statement(line, return_predicate, return_opcode)) {
                    output << settle_exit(return_predicate, return_opcode,
                                          ++scratch_id, function_registers);
                    continue;
                }
                if (const auto operation = parse_memory_op(line); operation) {
                    if (operation->kind == AccessKind::Read) {
                        output << settle_log(*operation, ++scratch_id);
                        ++result.coverage.rewritten_instructions;
                        result.modified = true;
                    }
                    // Stores are not modeled in settle mode.
                    output << line << '\n';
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
                    output << "    mov.u64 " << pf("e") << ", %gridid;\n";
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
                    ++result.coverage.unsupported_instructions;
                    result.coverage.unsupported_opcodes.push_back(opcode);
                }
            }
            pending_statement.clear();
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
            output << settle_prologue();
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
            output << "    mov.u64 %hbfsim_pfk_e, %gridid;\n";
            output << "    add.u64 %hbfsim_pfk_e, %hbfsim_pfk_e, 1;\n";
        }
    }
    result.output_ptx = output.str();
    if (result.modified) {
        append_device_helper(result.output_ptx,
                             request.trusted_existing_helper);
    }
    return result;
}

std::string embedded_device_helper_sha256()
{
    const auto helper=embedded_device_helper();
    unsigned char hash[SHA256_DIGEST_LENGTH];
    SHA256(reinterpret_cast<const unsigned char*>(helper.data()),helper.size(),hash);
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