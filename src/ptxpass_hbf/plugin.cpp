#include "hbfsim/durable_append.hpp"
#include "transform.hpp"
#include <hbfsim/fast_capacity.hpp>
#include <hbfsim/fast_impl.hpp>
#include <hbfsim/fast_flash.hpp>
#include <hbfsim/fast_refetch.hpp>
#include <hbfsim/timing_future_abi.hpp>
#include <hbfsim/coverage.hpp>
#if defined(HBFSIM_ENABLE_TIMING_FUTURES)
#include "future_transform.hpp"
#endif

#include <json.hpp>
#include "ptx_hash.hpp"

#include <array>
#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <mutex>
#include <map>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace {

nlohmann::json pass_config()
{
    return {
        {"name", "hbf_memory"},
        {"description",
         "Rewrite supported global memory accesses through HBFSim"},
        {"attach_points",
         {{"includes", {"^kprobe/.*$"}},
          {"excludes", {"^kprobe/__(?:hbfsim|bpftime)_.*$"}}}},
        {"attach_type", 8},
        {"parameters",
         {{"resolver", "__hbfsim_resolve"},
          {"fault_handler", "__hbfsim_fault"},
          {"emit_coverage", true}}},
        {"validation",
         {{"require_entry", true},
          {"require_ret", true},
          {"ptx_version_min", "8.7"}}},
    };
}

struct PassParameter {
    std::size_t index;
    std::size_t offset;
    std::size_t width;
    std::string name;
    std::string kind;
};

std::size_t scalar_width(const std::string& type)
{
    if (type == "pred") {
        return 1;
    }
    static const std::regex bits(R"([A-Za-z]+([0-9]+))");
    std::smatch match;
    if (!std::regex_match(type, match, bits)) {
        return 0;
    }
    return static_cast<std::size_t>(std::stoul(match[1].str())) / 8;
}

std::size_t align_up(std::size_t value, std::size_t alignment)
{
    return alignment == 0 ? value
                          : (value + alignment - 1) / alignment * alignment;
}

bool parameter_feeds_memory_address(const std::string& body,
                                    const std::string& parameter_name)
{
    // NVCC 13 emits `.ptr` for the fixture parameters, while NVCC 12.8
    // emits plain `.u64` and makes the pointer nature explicit in the body:
    // ld.param -> cvta.to.global -> address arithmetic -> ld/st.global.
    // Track only values that cross cvta.to.global as pointer bases.  A plain
    // u64 scalar used as an address offset therefore remains scalar.
    const std::regex instruction(
        R"((?:^|\n)\s*(?:@!?%[A-Za-z0-9_$]+\s+)?([A-Za-z][A-Za-z0-9_.]*)\s+([^;]+);)");
    const std::regex register_token(R"(%[A-Za-z][A-Za-z0-9_$]*)");
    const std::regex parameter_source(
        R"(\[\s*)" + parameter_name + R"((?:\s*\+\s*0)?\s*\])");
    std::vector<std::string> generic_values;
    std::vector<std::string> pointer_values;
    const auto has = [](const std::vector<std::string>& values,
                        const std::string& value) {
        return std::find(values.begin(), values.end(), value) != values.end();
    };
    const auto erase = [](std::vector<std::string>& values,
                          const std::string& value) {
        values.erase(std::remove(values.begin(), values.end(), value),
                     values.end());
    };
    const auto registers = [&](const std::string& text) {
        std::vector<std::string> result;
        for (std::sregex_iterator it(text.begin(), text.end(), register_token),
                                  end;
             it != end; ++it) {
            result.push_back(it->str());
        }
        return result;
    };
    for (std::sregex_iterator it(body.begin(), body.end(), instruction), end;
         it != end; ++it) {
        const auto opcode = (*it)[1].str();
        const auto operands = (*it)[2].str();
        const auto regs = registers(operands);

        const auto bracket = operands.find('[');
        const bool memory_opcode =
            opcode.find(".global") != std::string::npos ||
            std::regex_match(opcode, std::regex(
                R"((?:ld|st|atom|red)\.(?:[subf][0-9]+|b[0-9]+))"));
        if (bracket != std::string::npos && memory_opcode &&
            (opcode.starts_with("ld.") || opcode.starts_with("st.") ||
             opcode.starts_with("atom.") || opcode.starts_with("red."))) {
            const auto close = operands.find(']', bracket + 1);
            const auto address = operands.substr(
                bracket + 1, close == std::string::npos
                                 ? std::string::npos
                                 : close - bracket - 1);
            for (const auto& reg : registers(address)) {
                // Retain the legacy direct ld.param->memory-address case,
                // while also accepting a base proven by cvta propagation.
                if (has(generic_values, reg) || has(pointer_values, reg))
                    return true;
            }
        }
        if (regs.empty()) continue;
        const auto& destination = regs.front();
        bool generic = false;
        bool pointer = false;
        if ((opcode == "ld.param.u64" || opcode == "ld.param.b64") &&
            std::regex_search(operands, parameter_source)) {
            generic = true;
        } else if (opcode == "cvta.to.global.u64") {
            for (std::size_t index = 1; index < regs.size(); ++index)
                pointer = pointer || has(generic_values, regs[index]) ||
                          has(pointer_values, regs[index]);
        } else if (opcode == "mov.u64" || opcode == "mov.b64") {
            for (std::size_t index = 1; index < regs.size(); ++index) {
                generic = generic || has(generic_values, regs[index]);
                pointer = pointer || has(pointer_values, regs[index]);
            }
        } else if (opcode == "add.u64" || opcode == "add.s64") {
            for (std::size_t index = 1; index < regs.size(); ++index)
                pointer = pointer || has(pointer_values, regs[index]);
        }
        // Kill only for instructions that actually write their first operand.
        // Predicated writes preserve the old value on the untaken path, so
        // retain its taint and merge the new classification conservatively.
        const bool predicated = it->str().find('@') != std::string::npos;
        const bool writes_destination =
            !opcode.starts_with("st.") && !opcode.starts_with("red.") &&
            !opcode.starts_with("bra") && !opcode.starts_with("ret") &&
            !opcode.starts_with("bar.") && !opcode.starts_with("membar.");
        if (writes_destination && !predicated) {
            erase(generic_values, destination);
            erase(pointer_values, destination);
        }
        if (generic) generic_values.push_back(destination);
        if (pointer) pointer_values.push_back(destination);
    }
    return false;
}

std::vector<PassParameter> decode_parameters(const std::string& declarations,
                                             const std::string& body)
{
    static const std::regex parameter(
        R"(\.param((?:\s+\.[A-Za-z][A-Za-z0-9_]*(?:\s+\d+)?)*)\s+([A-Za-z0-9_$.]+)(?:\[(\d+)\])?)");
    static const std::regex type_qualifier(
        R"(\.(pred|[A-Za-z]+[0-9]+)(?:\s|$))");
    static const std::regex alignment_qualifier(R"(\.align\s+(\d+))");
    std::vector<PassParameter> parameters;
    std::size_t index = 0;
    std::size_t offset = 0;
    for (std::sregex_iterator
             it(declarations.begin(), declarations.end(), parameter),
         last;
         it != last; ++it, ++index) {
        const auto qualifiers = (*it)[1].str();
        std::smatch type_match;
        if (!std::regex_search(qualifiers, type_match, type_qualifier)) {
            continue;
        }
        const auto type = type_match[1].str();
        const auto name = (*it)[2].str();
        const bool aggregate = (*it)[3].matched;
        const std::size_t element_width = scalar_width(type);
        const std::size_t width =
            aggregate ? element_width *
                            static_cast<std::size_t>(std::stoul((*it)[3].str()))
                      : element_width;
        const bool pointer_qualified =
            qualifiers.find(".ptr") != std::string::npos;
        std::smatch alignment_match;
        const std::size_t alignment =
            !pointer_qualified &&
                    std::regex_search(qualifiers, alignment_match,
                                      alignment_qualifier)
                ? static_cast<std::size_t>(
                      std::stoul(alignment_match[1].str()))
                : std::min<std::size_t>(width, 8);
        offset = align_up(offset, alignment);
        std::string kind = "scalar";
        if (aggregate) {
            kind = "opaque_aggregate";
        } else if ((type == "u64" || type == "b64") &&
                   (pointer_qualified ||
                    parameter_feeds_memory_address(body, name))) {
            kind = "pointer";
        }
        parameters.push_back({index, offset, width, name, std::move(kind)});
        offset += width;
    }
    return parameters;
}

// Preserve the legacy synchronous finder and decoding behavior.
std::vector<PassParameter> parameter_metadata(const std::string& ptx,
                                              const std::string& kernel)
{
    const auto entry=ptx.find(".entry "+kernel);
    if(entry==std::string::npos)return {};
    const auto begin=ptx.find('(',entry);
    const auto end=begin==std::string::npos ? std::string::npos : ptx.find(')',begin);
    if(end==std::string::npos)return {};
    const auto body_begin=ptx.find('{',end);
    auto body_end=std::string::npos;int depth=0;
    for(auto cursor=body_begin;cursor!=std::string::npos && cursor<ptx.size();++cursor) {
        if(ptx[cursor]=='{')++depth;
        else if(ptx[cursor]=='}' && --depth==0){body_end=cursor;break;}
    }
    if(body_begin==std::string::npos || body_end==std::string::npos)return {};
    return decode_parameters(ptx.substr(begin+1,end-begin-1),
                             ptx.substr(body_begin+1,body_end-body_begin-1));
}

#if defined(HBFSIM_ENABLE_TIMING_FUTURES)
std::vector<PassParameter> future_parameter_metadata(const std::string& ptx,
                                                     const hbfsim::ptx::Function& function)
{
    const auto masked=hbfsim::ptx::masked_ptx_source(ptx);
    // The admitted scalar header is flat. Its only following attributes are
    // validated reqntid/maxntid dimensions, which contain no parentheses.
    // Anchor to that selected body's byte span, never to another name search.
    const auto end=masked.rfind(')',function.body_begin);
    const auto begin=end==std::string::npos ? std::string::npos : masked.rfind('(',end);
    if(begin==std::string::npos || begin>=end || end>=function.body_begin)
        throw std::invalid_argument("invalid validated future parameter span");
    auto parameters=decode_parameters(masked.substr(begin+1,end-begin-1),
        masked.substr(function.body_begin+1,function.body_end-function.body_begin-1));
    if(parameters.size()!=function.parameter_types.size())
        throw std::invalid_argument("future parameter manifest count mismatch");
    for(const auto& p:parameters) {
        const auto type=function.parameter_types.find(p.name);
        if(type==function.parameter_types.end() || scalar_width(type->second)!=p.width || p.kind=="opaque_aggregate")
            throw std::invalid_argument("future parameter manifest type mismatch");
    }
    return parameters;
}
#endif

constexpr std::string_view module_identity_symbol = "__hbfsim_module_identity";

using hbfsim::ptx::sha256;

std::string
hex_identity(const std::array<unsigned char, SHA256_DIGEST_LENGTH>& identity)
{
    std::ostringstream output;
    output << std::hex << std::setfill('0');
    for (const auto byte : identity) {
        output << std::setw(2) << static_cast<unsigned>(byte);
    }
    return output.str();
}

class TrustedModuleRegistry {
  public:
    struct Identity {
        std::string value;
        bool previously_emitted;
        std::string mode{"synchronous"};
        std::string original;
        std::vector<std::string> kernels;
        std::map<std::string,std::string> kernel_manifests;
    };

    Identity identity_for(const std::string& ptx,const std::string& mode)
    {
        const auto state = hex_identity(sha256(ptx));
        std::lock_guard lock(mutex_);
        if (ptx.find(module_identity_symbol) == std::string::npos) {
            if (mode=="synchronous") return {.value=state,.previously_emitted=false,.mode=mode};
            const auto contract=hbfsim::future_contract_json(state,hbfsim::ptx::embedded_device_helper_sha256());
            return {.value=hbfsim::future_contract_identity(contract),.previously_emitted=false,.mode=mode,.original=ptx};
        }
        const auto found = emitted_states_.find(state);
        if (found == emitted_states_.end()) {
            throw std::invalid_argument(
                "untrusted preexisting HBFSim module identity");
        }
        if (found->second.mode!=mode) throw std::invalid_argument("transform_mode_mismatch");
        auto identity=found->second;identity.previously_emitted=true;return identity;
    }

    void record(const std::string& emitted_ptx, const Identity& identity)
    {
        std::lock_guard lock(mutex_);
        emitted_states_.insert_or_assign(hex_identity(sha256(emitted_ptx)),
                                         identity);
    }

  private:
    std::mutex mutex_;
    std::unordered_map<std::string, Identity> emitted_states_;
};

TrustedModuleRegistry& trusted_modules()
{
    static TrustedModuleRegistry registry;
    return registry;
}

std::string inject_module_identity(std::string ptx, const std::string& identity,
                                  std::size_t safe_boundary=std::string::npos)
{
    if (ptx.find(module_identity_symbol) != std::string::npos) {
        return ptx;
    }
    const auto directives_end = ptx.find(".address_size");
    const auto newline = directives_end == std::string::npos
                             ? std::string::npos
                             : ptx.find('\n', directives_end);
    const auto insert = safe_boundary!=std::string::npos ? safe_boundary :
        (newline == std::string::npos ? 0 : newline + 1);
    std::ostringstream declaration;
    declaration << (safe_boundary==std::string::npos ? "" : "\n")
                << ".visible .const .align 8 .b8 " << module_identity_symbol
                << "[32] = {";
    for (std::size_t index = 0; index < SHA256_DIGEST_LENGTH; ++index) {
        if (index != 0) {
            declaration << ", ";
        }
        declaration << "0x" << identity.substr(index * 2, 2);
    }
    declaration << "};\n";
    ptx.insert(insert, declaration.str());
    return ptx;
}

std::string ptx_target(const std::string& ptx)
{
    static const std::regex target(R"(^\s*\.target\s+([^,\s]+))",
                                   std::regex::multiline);
    std::smatch match;
    return std::regex_search(ptx, match, target) ? match[1].str() : "";
}

void append_manifest(const nlohmann::json& manifest)
{
    const char* path = std::getenv("HBFSIM_PASS_MANIFEST_PATH");
    if (path == nullptr || path[0] == '\0') {
        return;
    }
    const std::string line = manifest.dump() + '\n';
    hbfsim::append_durable_line(path, line);
}

int copy_output(const std::string& text, int length, char* output)
{
    if (length <= 0 || output == nullptr) return 66;
    if (text.size() >= static_cast<std::size_t>(length)) return -ENOSPC;
    std::memcpy(output, text.c_str(), text.size() + 1);
    return 0;
}

bool hbf_relevant_unsupported_opcode(const std::string& opcode)
{
    static const std::regex non_hbf_space(
        R"(^(?:ld|st)\.(?:param|local|shared|const)(?:\.|$))");
    return !std::regex_search(opcode, non_hbf_space);
}

}  // namespace

extern "C" void print_config(int length, char* output)
{
    if (length <= 0 || output == nullptr) {
        return;
    }
    const auto text = pass_config().dump();
    std::snprintf(output, static_cast<std::size_t>(length), "%s", text.c_str());
}

extern "C" int process_input(const char* input, int length, char* output)
{
    try {
        if (input == nullptr) {
            return 65;
        }
        const auto root = nlohmann::json::parse(input);
        const auto& request_json = root.at("input");
        const auto mode=request_json.value("transform_mode","synchronous");
        if (mode!="synchronous" && mode!=hbfsim::timing_future::kMode) {
            (void)copy_output(nlohmann::json{{"error","unsupported_transform_mode"}}.dump(),length,output);
            return 65;
        }
        hbfsim::ptx::TransformRequest request{
            .full_ptx = request_json.at("full_ptx").get<std::string>(),
            .to_patch_kernel = request_json.value("to_patch_kernel", ""),
            .global_ebpf_map_info_symbol =
                request_json.value("global_ebpf_map_info_symbol", "map_info"),
            .ebpf_communication_data_symbol = request_json.value(
                "ebpf_communication_data_symbol", "constData"),
            .transform_mode=mode,
            // FAST-path pre-filter (include/hbfsim/fast_prefilter.hpp): the
            // same switch the runtime reads to build the pre-filter cells.
            // HBFSIM_FAST_PREFILTER=1: per-access check; =2: launch
            // constants hoisted to function entry.
            .fast_prefilter=mode=="synchronous" &&
                (request_json.value("fast_prefilter",false) ||
                 [] { const char* v=std::getenv("HBFSIM_FAST_PREFILTER");
                      return v!=nullptr && (std::string_view{v}=="1" ||
                                            std::string_view{v}=="2"); }()),
            .fast_prefilter_hoist=request_json.value("fast_prefilter_hoist",false) ||
                [] { const char* v=std::getenv("HBFSIM_FAST_PREFILTER");
                     return v!=nullptr && std::string_view{v}=="2"; }(),
        };
        // FAST implementation (include/hbfsim/fast_impl.hpp): settle by default,
        // the helper when HBFSIM_FAST_IMPL=helper or when HBFSIM_FAST_PROFILE names
        // a profile settle mode cannot model (the manifest records the reason).
        const char* fast_impl_reason="";
        std::string l2_priority_reason;
        if (mode=="synchronous") {
            const auto choice=hbfsim::fast_impl::choose_from_environment();
            request.fast_settle=choice.settle;
            const auto consume=hbfsim::fast_impl::consume_from_environment();
            request.fast_consume=choice.settle && consume.consume;
            request.fast_consume_slack=request.fast_consume && consume.slack;
            request.fast_wait=choice.settle && consume.wait;
            request.fast_wait_or_slack=consume.automatic;
            if (request.fast_wait) request.fast_page_shift=hbfsim::fast_impl::page_shift_from_environment();
            request.fast_access_count=request.fast_wait && hbfsim::fast_impl::access_count_from_environment();
            request.fast_wait_each_load=request.fast_wait && hbfsim::fast_impl::each_load_from_environment();
            request.fast_wait_exposed_copies=request.fast_wait && hbfsim::fast_impl::exposed_copies_from_environment();
            if (request.fast_wait) {
                request.triton_shared_bytes = request_json.value("triton_shared_bytes", 0U);
            }
            request.fast_auto_serial=request.fast_wait && consume.automatic &&
                !std::getenv("HBFSIM_FAST_CONSUME") && !std::getenv("HBFSIM_FAST_SERIAL_KERNEL");
            // A pool behind the HBM cache: the cache claim (fast_settle_cache.hpp).
            request.fast_cache=choice.settle && choice.cache;
            request.fast_interleaved=choice.interleaved;
            request.fast_native=choice.native && request.fast_wait;
            request.fast_uncached=choice.uncached;
            request.fast_random_cache=choice.random_cache;
            request.fast_shared_link=[] { const char* v=std::getenv("HBFSIM_SHARED_POOL"); return v!=nullptr && *v!='\0'; }();
            fast_impl_reason=choice.reason;
            // FAST capacity (include/hbfsim/fast_capacity.hpp): HBFSIM_CAPACITY=1
            // declares capacity ranges; not with the cached or interleaved claim
            // (the runtime refuses capacity ranges on such pools).
            request.fast_capacity=request.fast_settle && !request.fast_cache &&
                !request.fast_interleaved &&
                hbfsim::fast_capacity::capacity_declared(std::getenv("HBFSIM_CAPACITY"));
            if (request.fast_settle) {
                // L2 eviction priority of HBF reads (HBFSIM_HBF_L2_PRIORITY or
                // the profile key hbf_l2_priority; default unchanged).
                const auto l2=hbfsim::fast_impl::l2_priority_from_environment();
                request.l2_priority=l2.value;
                l2_priority_reason=l2.reason;
                // Whether copies may carry the hint depends on the device the
                // module runs on (asked only when a priority is requested).
                if (request.l2_priority!="unchanged" && !request.l2_priority.empty())
                    request.device_compute_capability=hbfsim::fast_impl::device_cc_from_environment();
                // Re-fetch option (include/hbfsim/fast_refetch.hpp).
                request.fast_refetch=hbfsim::fast_refetch::enabled(std::getenv("HBFSIM_FAST_REFETCH"));
                // Flash effects of the claims (include/hbfsim/fast_flash.hpp).
                request.fast_flash=(request.fast_consume || request.fast_wait) && !request.fast_cache &&
                    !request.fast_interleaved &&
                    hbfsim::fast_flash::enabled(std::getenv("HBFSIM_FAST_FLASH"));
                request.fast_banks=request.fast_wait && hbfsim::fast_impl::bank_queues_from_environment();
                request.fast_block_frequency=request.fast_wait && hbfsim::fast_impl::block_frequency_from_environment();
                // Request sizes, for a pool with bandwidth_by_request_bytes.
                request.request_bytes=hbfsim::fast_impl::request_bytes_from_environment();
                // Loads of memory the L2 cache does not keep.
                request.fast_every_read=hbfsim::fast_impl::every_read_from_environment();
            }
            if (request.fast_settle) {
                // The settle area and the pre-filter share one snapshot slot
                // (ControlSnapshotHead::fast_area_address); settle owns it.
                request.fast_prefilter=false;
                request.fast_prefilter_hoist=false;
                // Native register counts for the settle waves: HBFSIM_PTXAS
                // ("off" disables), else the toolkit ptxas found at build time.
                const char* ptxas=std::getenv("HBFSIM_PTXAS");
                if (ptxas!=nullptr && *ptxas!='\0') {
                    if (std::string_view{ptxas}!="off") request.ptxas=ptxas;
                } else {
#if defined(HBFSIM_DEFAULT_PTXAS)
                    request.ptxas=HBFSIM_DEFAULT_PTXAS;
#endif
                }
            }
        }
        if(mode==hbfsim::timing_future::kMode &&
            (request_json.contains("maximum_thread_futures") || request_json.contains("maximum_block_threads")))
            throw std::invalid_argument("fixed_future_resource_contract: thread=16 block=1024");
        auto trusted_identity =
            trusted_modules().identity_for(request.full_ptx,mode);
        if (mode==hbfsim::timing_future::kMode && !hbfsim::timing_future::kUnitComplete) {
            (void)copy_output(nlohmann::json{{"error","timing_future_unit_incomplete"},
                {"transform_identity",trusted_identity.value}}.dump(),length,output);
            return 65;
        }
        request.trusted_existing_helper =
            trusted_identity.previously_emitted;
        nlohmann::json future_fields=nlohmann::json::object();
        std::vector<PassParameter> parameters;
        std::size_t identity_boundary=std::string::npos;
#if defined(HBFSIM_ENABLE_TIMING_FUTURES)
        if (mode==hbfsim::timing_future::kMode) {
            request.full_ptx=trusted_identity.original;
            if (std::find(trusted_identity.kernels.begin(),trusted_identity.kernels.end(),request.to_patch_kernel)==trusted_identity.kernels.end())
                trusted_identity.kernels.push_back(request.to_patch_kernel);
            request.future_kernels=trusted_identity.kernels;
            const auto parsed=hbfsim::ptx::parse_module_spanned(request.full_ptx,request.to_patch_kernel);
            identity_boundary=parsed.address_size_directive.end;
            const auto emission=hbfsim::ptx::emit_timing_futures(request.full_ptx,request.to_patch_kernel);
            const auto& f=*std::find_if(parsed.functions.begin(),parsed.functions.end(),[&](const auto& f){return f.name==request.to_patch_kernel;});
            parameters=future_parameter_metadata(request.full_ptx,f);
            const auto dims=[](const auto& value) { return value.value_or(std::array<std::uint32_t,3>{}); };
            future_fields={
                {"transform_mode",mode},
                {"future_requirements",{{"abi_version",1},{"struct_bytes",48},{"token_bytes",64},
                    {"metadata_version",1},{"metadata_bytes",32},{"shared_control_abi",4},
                    {"maximum_thread_futures",16},{"maximum_block_threads",1024},
                    {"required_capabilities",1},{"reserved",0}}},
                {"future_contract",nlohmann::json::parse(hbfsim::future_contract_json(
                    hex_identity(sha256(request.full_ptx)),hbfsim::ptx::embedded_device_helper_sha256()))},
                {"future_kernel",{{"static_producers",emission.allocated_thread_futures},
                    {"maximum_block_threads",emission.assumed_maximum_block_threads},
                    {"required_threads",dims(f.required_thread_dimensions)},
                    {"maximum_threads",dims(f.maximum_thread_dimensions)}}}};
        }
#endif
        auto transformed = hbfsim::ptx::transform_ptx(request);
        const auto& identity = trusted_identity.value;
        transformed.output_ptx =
            inject_module_identity(std::move(transformed.output_ptx), identity,identity_boundary);
        if (mode==hbfsim::timing_future::kMode) {
            const hbfsim::timing_future::ModuleRequirements r{};
            std::ostringstream globals;
            const auto bytes=[&](const char* name,const unsigned char* data,std::size_t size) {
                globals<<"\n.visible .const .align 8 .b8 "<<name<<"["<<size<<"] = {";
                for(std::size_t i=0;i<size;++i)globals<<(i?", ":"")<<static_cast<unsigned>(data[i]);
                globals<<"};\n";
            };
            bytes("__hbfsim_timing_future_requirements_v1",reinterpret_cast<const unsigned char*>(&r),sizeof(r));
            const auto helper=sha256(std::string(hbfsim::ptx::embedded_device_helper()));
            bytes("__hbfsim_timing_future_helper_sha256_v1",helper.data(),helper.size());
            transformed.output_ptx.insert(identity_boundary,globals.str());
        }
        if(mode=="synchronous")parameters=parameter_metadata(request.full_ptx,request.to_patch_kernel);

        std::vector<std::string> relevant_unsupported;
        for (const auto& opcode : transformed.coverage.unsupported_opcodes) {
            if (hbf_relevant_unsupported_opcode(opcode)) {
                relevant_unsupported.push_back(opcode);
            }
        }

        // A bulk tensor copy reaches global memory through a TensorMap
        // descriptor, not through a pointer the parameter analysis can see, so
        // its parameters are classified scalar. While such a copy is reported
        // unsupported, every pointer-wide parameter is listed with it: the
        // gate then refuses a launch whose argument lies in an HBF range with
        // the TMA operation and its reason, instead of a generic one.
        const auto tma_unsupported = std::find_if(
            relevant_unsupported.begin(), relevant_unsupported.end(),
            [](const std::string& opcode) {
                return opcode.starts_with("cp.async.bulk.tensor.") ||
                       opcode.starts_with("cp.reduce.async.bulk.tensor.") ||
                       opcode.starts_with("cp.async.bulk.prefetch.tensor.");
            });
        nlohmann::json unsupported = nlohmann::json::array();
        if (!relevant_unsupported.empty()) {
            for (const auto& parameter : parameters) {
                if (parameter.kind != "scalar") {
                    unsupported.push_back(
                        {{"index", parameter.index},
                         {"operation", relevant_unsupported.front()}});
                } else if (tma_unsupported != relevant_unsupported.end() &&
                           parameter.width == 8) {
                    unsupported.push_back(
                        {{"index", parameter.index},
                         {"operation", *tma_unsupported}});
                }
            }
        }
        nlohmann::json parameters_json = nlohmann::json::array();
        for (const auto& parameter : parameters) {
            parameters_json.push_back({
                {"index", parameter.index},
                {"offset", parameter.offset},
                {"width", parameter.width},
                {"kind", parameter.kind},
            });
        }
        nlohmann::json manifest={
            {"module_id", "ptx:sha256:" + identity},
            {"kernel", request.to_patch_kernel},
            {"ptx_target", ptx_target(request.full_ptx)},
            {"instrumented",
             transformed.modified && relevant_unsupported.empty()},
            {"cubin_only", false},
            {"parameters", std::move(parameters_json)},
            {"unsupported_parameters", std::move(unsupported)},
            {"rewritten_instructions",
             transformed.coverage.rewritten_instructions},
            {"unsupported_instructions", relevant_unsupported.size()},
            {"unsupported_opcodes", relevant_unsupported},
        };
        if (transformed.coverage.tensor_map) manifest["tensor_map"] = true;
        if (request.fast_settle) manifest["fast_impl"]="settle";
        else if (mode=="synchronous") {
            manifest["fast_impl"]="helper";
            manifest["fast_impl_reason"]=fast_impl_reason;
        }
        if (request.fast_settle) {
            manifest["l2_priority"]=request.l2_priority.empty() ? "unchanged" : request.l2_priority;
            if (request.fast_refetch) manifest["fast_refetch"]="measure";
            if (request.fast_flash) manifest["fast_flash"]=true;
            if (request.fast_banks) manifest["fast_banks"]=true;
            if (request.fast_cache) manifest["fast_cache"]=true;
            if (request.fast_interleaved) manifest["fast_interleaved"]=true;
            if (request.fast_native) manifest["fast_native"]=true;
            if (request.fast_capacity) manifest["fast_capacity"]=true;
            if (request.request_bytes) manifest["request_bytes"]=true;
            if (request.fast_access_count && transformed.wait_mode=="wait") manifest["fast_access_count"]=true;
            if (transformed.auto_serial) manifest["fast_auto_serial"]=true;
            if (!l2_priority_reason.empty()) manifest["l2_priority_reason"]=l2_priority_reason;
            if (request.l2_priority!="unchanged" && !request.l2_priority.empty()) {
                manifest["l2_priority_loads"]=transformed.l2_priority_loads;
                manifest["l2_priority_copies"]=transformed.l2_priority_copies;
                manifest["l2_priority_device_cc"]=request.device_compute_capability;
                if (!transformed.l2_priority_copy_note.empty())
                    manifest["l2_priority_copy_note"]=transformed.l2_priority_copy_note;
            }
        }
        if (!transformed.wait_mode.empty()) manifest["fast_wait"]=transformed.wait_mode;
        if (transformed.wait_mode=="wait") manifest["fast_load_wait"]=request.fast_wait_each_load ? "each" : "together";
        if (request.fast_wait_exposed_copies && transformed.wait_mode=="wait") manifest["fast_copy_claims"]="exposed";
        if (!transformed.consume_refusal.empty()) manifest["fast_wait_reason"]=transformed.consume_refusal;
        if (transformed.inlined_calls != 0) manifest["fast_inlined_calls"]=transformed.inlined_calls;
        manifest.update(future_fields);
        if(mode==hbfsim::timing_future::kMode) {
            manifest["ptx_target"]="sm_120";
            manifest["rewritten_instructions"]=future_fields.at("future_kernel").at("static_producers");
            // Hash each exact complete manifest into module-owned read-only
            // storage. Original identity remains stable across selected kernels.
            trusted_identity.kernel_manifests[request.to_patch_kernel]=manifest.dump();
            std::ostringstream declarations;
            for(const auto& [kernel,text]:trusted_identity.kernel_manifests) {
                const auto hash=sha256(text);
                declarations<<"\n.visible .const .align 8 .b8 "<<hbfsim::future_kernel_contract_symbol(kernel)<<"[32] = {";
                for(std::size_t i=0;i<hash.size();++i)declarations<<(i?", ":"")<<static_cast<unsigned>(hash[i]);
                declarations<<"};\n";
            }
            transformed.output_ptx.insert(identity_boundary,declarations.str());
        }
        const auto response =
            nlohmann::json{
                {"output_ptx", transformed.output_ptx},
                {"modified", transformed.modified},
                {"transform_identity",identity},
                {"coverage",
                 {{"rewritten_instructions",
                   transformed.coverage.rewritten_instructions},
                  {"unsupported_instructions",
                   transformed.coverage.unsupported_instructions},
                  {"excluded_functions",
                   transformed.coverage.excluded_functions},
                  {"unsupported_opcodes",
                   transformed.coverage.unsupported_opcodes}}},
            }
                .dump();
        const auto status = copy_output(response, length, output);
        if (status == 0) {
            append_manifest(manifest);
            trusted_modules().record(transformed.output_ptx, trusted_identity);
        }
        return status;
    } catch (const nlohmann::json::exception& error) {
        std::fprintf(stderr, "ptxpass_hbf configuration error: %s\n",
                     error.what());
        return 64;
    } catch (const std::exception& error) {
        (void)copy_output(nlohmann::json{{"error",error.what()}}.dump(),length,output);
        std::fprintf(stderr, "ptxpass_hbf error: %s\n", error.what());
        return 70;
    }
}