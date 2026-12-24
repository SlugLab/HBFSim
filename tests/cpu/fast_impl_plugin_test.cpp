// The PTX pass picks the FAST implementation per module from the environment
// (include/hbfsim/fast_impl.hpp): settle when HBFSIM_FAST_PROFILE names a
// profile settle models, the helper on request, for a profile settle mode
// cannot model or when no profile is named; it records the choice and the
// reason in the pass manifest.
#include <json.hpp>
#include <hbfsim/device_cc.hpp>

#include <dlfcn.h>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#define CHECK(condition)                                                       \
    do {                                                                       \
        if (!(condition)) {                                                    \
            std::fprintf(stderr, "CHECK failed at line %d: %s\n", __LINE__,    \
                         #condition);                                          \
            std::exit(1);                                                      \
        }                                                                      \
    } while (false)

namespace {

const char* kModule = R"(.version 9.0
.target sm_120
.address_size 64

.visible .entry choice_kernel(
	.param .u64 choice_kernel_param_0,
	.param .u64 choice_kernel_param_1
)
{
	.reg .b32 	%r<3>;
	.reg .b64 	%rd<3>;
	ld.param.u64 	%rd1, [choice_kernel_param_0];
	ld.param.u64 	%rd2, [choice_kernel_param_1];
	ld.global.u32 	%r1, [%rd1];
	st.global.u32 	[%rd2], %r1;
	ret;
}
)";

using Process = int (*)(const char*, int, char*);

struct Outcome {
    std::string ptx;
    nlohmann::json manifest;
};

Outcome transform(Process process, const char* impl, const char* profile,
                  const std::string& manifest_path, const std::string& module = kModule)
{
    if (impl) setenv("HBFSIM_FAST_IMPL", impl, 1); else unsetenv("HBFSIM_FAST_IMPL");
    if (profile) setenv("HBFSIM_FAST_PROFILE", profile, 1); else unsetenv("HBFSIM_FAST_PROFILE");
    std::remove(manifest_path.c_str());
    setenv("HBFSIM_PASS_MANIFEST_PATH", manifest_path.c_str(), 1);
    const nlohmann::json request = {
        {"input", {{"full_ptx", module}, {"to_patch_kernel", "choice_kernel"}}}};
    std::vector<char> output(16 << 20);
    const auto status = process(request.dump().c_str(), static_cast<int>(output.size()), output.data());
    CHECK(status == 0);
    Outcome outcome;
    outcome.ptx = nlohmann::json::parse(output.data()).at("output_ptx").get<std::string>();
    std::ifstream input(manifest_path);
    std::string line;
    CHECK(std::getline(input, line));
    outcome.manifest = nlohmann::json::parse(line);
    return outcome;
}

// Two independent base registers, neither a pointer chain nor a gathered
// stream. HBFSIM_FAST_LOAD_WAIT=together: a read or overwrite of either result, or
// a control-flow boundary, settles both pending pages together. The second use has
// no separate wait. By default each use has its own, and a forward branch has none.
void check_pending_loads(Process process, const std::string& profile, const std::string& manifest)
{
    const std::string load_a = "ld.global.u32 %r1, [%rd1];";
    const std::string load_b = "ld.global.u32 %r2, [%rd2];";
    const std::string independent = "mov.b32 %r0, 11;";
    const std::string use_a = "add.u32 %r0, %r0, %r1;";
    const std::string use_b = "xor.b32 %r0, %r0, %r2;";
    const std::string wait = "// HBFSim FAST wait: use ";
    for (const bool reverse : {false, true}) {
        const auto& first = reverse ? use_b : use_a;
        const auto& second = reverse ? use_a : use_b;
        for (const std::string boundary : {"", "$join:\n", "bra $join;\n$join:\n",
                                           "mov.b32 %r1, 17;\n", "mov.b32 %r2, 19;\n"}) {
            std::string input = kModule;
            input.erase(input.find("ld.global.u32"));
            input += load_a + "\n" + load_b + "\n" + independent + "\n" + boundary +
                     first + "\n" + second + "\nst.global.u32 [%rd2], %r0;\nret;\n}\n";
            const auto apart = transform(process, "settle", profile.c_str(), manifest, input);
            const auto own = apart.ptx.substr(apart.ptx.find(".entry choice_kernel"));
            const auto one = own.find(wait), two = own.find(wait, one + 1);
            CHECK(one < own.find(first));
            if (boundary.find("$join") == std::string::npos) {
                CHECK(two != std::string::npos && own.find(wait, two + 1) == std::string::npos && two < own.find(second));
            } else {
                // The deadlines go over the branch as one.
                CHECK(own.find("$join:") < one && two == std::string::npos);
            }
            setenv("HBFSIM_FAST_LOAD_WAIT", "together", 1);
            const auto o = transform(process, "settle", profile.c_str(), manifest, input);
            unsetenv("HBFSIM_FAST_LOAD_WAIT");
            CHECK(o.manifest.value("fast_wait", "") == "wait" && !o.manifest.contains("fast_wait_reason"));
            CHECK(o.manifest.value("fast_cache", false) && o.manifest.value("fast_banks", false));
            const auto body = o.ptx.substr(o.ptx.find(".entry choice_kernel"));
            const auto at = body.find(wait);
            CHECK(body.find(load_a) < body.find(load_b) && body.find(load_b) < body.find(independent));
            CHECK(body.find(independent) < at && at < body.find(first));
            CHECK(body.find(first) < body.find(second) && body.find(second) != std::string::npos);
            if (!boundary.empty()) {
                const auto edge = body.find(boundary.substr(0, boundary.find('\n')));
                CHECK(at < edge && edge < body.find(first));
            }
            CHECK(body.find(wait, at + 1) == std::string::npos);
            // Check both page states and their common warp deadline, not just
            // the placement of a comment in the straight-line code.
            const auto a = body.find("mov.b64 {%hwx_lo0, %hwx_hi0}, %hwl_v");
            const auto b = body.find("mov.b64 {%hwx_lo1, %hwx_hi1}, %hwl_v");
            const std::string maximum = "@%hwx_p max.s32 %hwx_r, %hwx_r, %hwx_u;";
            const auto m1 = body.find(maximum);
            const auto m2 = body.find(maximum, m1 + 1);
            const auto lanes = body.find("redux.sync.max.s32 %hwx_r, %hwx_r, %hwx_am;");
            CHECK(a < b && b < m1 && m1 < m2 && m2 < lanes && lanes != std::string::npos);
        }
    }
}

bool settle_emitted(const Outcome& o)
{
    const auto entry = o.ptx.find(".entry choice_kernel");
    const auto end = o.ptx.find("\n}\n", entry);
    const auto body = o.ptx.substr(entry, end - entry);
    return (body.find("__hbfsim_settle_enter") != std::string::npos ||
            body.find("// HBFSim FAST wait") != std::string::npos) &&
           body.find("__hbfsim_resolve") == std::string::npos;
}

bool helper_emitted(const Outcome& o)
{
    const auto entry = o.ptx.find(".entry choice_kernel");
    const auto end = o.ptx.find("\n}\n", entry);
    const auto body = o.ptx.substr(entry, end - entry);
    return body.find("__hbfsim_resolve") != std::string::npos &&
           body.find("__hbfsim_settle_enter") == std::string::npos;
}

}  // namespace

int main(int argc, char** argv)
{
    CHECK(argc == 3);  // <plugin.so> <source dir>
    void* plugin = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (plugin == nullptr) {
        std::fprintf(stderr, "dlopen: %s\n", dlerror());
        return 1;
    }
    auto process = reinterpret_cast<Process>(dlsym(plugin, "process_input"));
    CHECK(process != nullptr);
    const std::string source = argv[2];
    const std::string a3 = source + "/configs/profiles/arch/a3.json";
    const std::string a1 = source + "/configs/profiles/arch/a1.json";
    const std::string flash = source + "/configs/profiles/hbf-flash-application16k-2tib.json";
    const std::string manifest = "fast_impl_plugin_manifest.jsonl";

    // No profile named: the helper, with the reason recorded.
    auto o = transform(process, nullptr, nullptr, manifest);
    CHECK(helper_emitted(o));
    CHECK(o.manifest.value("fast_impl", "") == "helper");
    CHECK(o.manifest.value("fast_impl_reason", "") == "no_fast_profile");
    // A profile settle models: settle.
    o = transform(process, nullptr, a3.c_str(), manifest);
    CHECK(settle_emitted(o));
    CHECK(o.manifest.value("fast_impl", "") == "settle");
    // A pool behind the HBM cache: settle with the cache claim.
    o = transform(process, nullptr, a1.c_str(), manifest);
    CHECK(settle_emitted(o));
    CHECK(o.manifest.value("fast_impl", "") == "settle");
    CHECK(o.manifest.value("fast_cache", false));
    CHECK(o.ptx.find("%hwx_dr") != std::string::npos);
    CHECK(o.ptx.find("__hbfsim_settle_cache, (") == std::string::npos);  // no call
    // It serves runs of every placement: cache, stacks, banks and shared link.
    CHECK(o.manifest.value("fast_banks", false));
    CHECK(o.ptx.find("and.b32 %hwx_u, %hwx_u, 4294967268;") != std::string::npos);
    setenv("HBFSIM_FAST_CONSUME", "slack", 1);
    o = transform(process, nullptr, a1.c_str(), manifest);
    CHECK(o.ptx.find("__hbfsim_settle_cache, (") != std::string::npos);
    unsetenv("HBFSIM_FAST_CONSUME");
    o = transform(process, nullptr, a3.c_str(), manifest);
    CHECK(!o.manifest.contains("fast_cache"));
    CHECK(o.ptx.find("[__hbfsim_wait_view") != std::string::npos);
    CHECK(o.ptx.find("__hbfsim_settle_cache, (") == std::string::npos);
    // A profile it cannot model: the helper, with the reason recorded.
    o = transform(process, "auto", flash.c_str(), manifest);
    CHECK(helper_emitted(o));
    CHECK(o.manifest.value("fast_impl_reason", "") == "no_architecture_pools");
    // A profile that cannot be read: the helper (it models every profile).
    o = transform(process, nullptr, "/nonexistent/profile.json", manifest);
    CHECK(helper_emitted(o));
    CHECK(o.manifest.value("fast_impl_reason", "") == "fast_profile_unreadable");
    // Explicit choices win over the profile.
    o = transform(process, "helper", a3.c_str(), manifest);
    CHECK(helper_emitted(o));
    CHECK(o.manifest.value("fast_impl_reason", "") == "requested");
    o = transform(process, "settle", a1.c_str(), manifest);
    CHECK(settle_emitted(o));
    check_pending_loads(process, a1, manifest);
    // Default (HBFSIM_FAST_CONSUME unset): the in-kernel wait for every kind of
    // pool. The accounting of accesses is built in on request.
    for (const char* profile : {"a1", "a2", "a3", "a4-interleaved", "a5-hbf-pool", "a4-pcie"}) {
        o = transform(process, nullptr, (source + "/configs/profiles/arch/" + profile + ".json").c_str(), manifest);
        CHECK(o.manifest.value("fast_wait", "") == "wait" && !o.manifest.contains("fast_wait_reason"));
    }
    // The two placements behind the HBM cache build the same claims.
    for (const char* profile : {"a1", "a5-hbf-pool"}) {
        o = transform(process, nullptr, (source + "/configs/profiles/arch/" + profile + ".json").c_str(), manifest);
        CHECK(o.ptx.find("and.b32 %hwx_u, %hwx_u, 4294967268;") != std::string::npos);
    }
    // A link that processes share: the last warp also asks the link's host.
    setenv("HBFSIM_SHARED_POOL", "/dev/null", 1);
    o = transform(process, nullptr, (source + "/configs/profiles/arch/a5-hbf-pool.json").c_str(), manifest);
    CHECK(o.manifest.value("fast_wait", "") == "wait");
    CHECK(o.ptx.find("st.release.sys.global.u64") != std::string::npos);
    unsetenv("HBFSIM_SHARED_POOL");
    // What it leaves out: an HBM cache that replaces pages at random.
    std::string text;
    {
        std::ifstream in(a1);
        text.assign(std::istreambuf_iterator<char>(in), {});
    }
    const auto at = text.find("\"clock\"");
    CHECK(at != std::string::npos);
    const std::string random = "fast_impl_plugin_random.json";
    std::ofstream(random) << text.replace(at, 7, "\"random\"");
    o = transform(process, nullptr, random.c_str(), manifest);
    CHECK(o.manifest.value("fast_wait", "") == "slack");
    CHECK(o.manifest.value("fast_wait_reason", "") == "wait_random_cache");
    o = transform(process, nullptr, a3.c_str(), manifest);
    CHECK(o.manifest.value("fast_wait", "") == "wait");
    CHECK(!o.manifest.contains("fast_wait_reason") && !o.manifest.contains("fast_access_count"));
    CHECK(o.ptx.find("// HBFSim FAST wait") != std::string::npos);
    CHECK(o.ptx.find("__hbfsim_settle_enter2, (") == std::string::npos);
    CHECK(o.ptx.find(", __hbfsim_access_accounting_by_sm;") == std::string::npos);
    setenv("HBFSIM_FAST_ACCESS_COUNT", "1", 1);
    o = transform(process, nullptr, a3.c_str(), manifest);
    CHECK(o.manifest.value("fast_access_count", false));
    CHECK(o.ptx.find(", __hbfsim_access_accounting_by_sm;") != std::string::npos);
    unsetenv("HBFSIM_FAST_ACCESS_COUNT");
    // Every ordinary load has a wait of its own, unless one wait for all of them is asked for.
    o = transform(process, nullptr, a3.c_str(), manifest);
    CHECK(o.manifest.value("fast_load_wait", "") == "each");
    const auto each = o.ptx;
    for (const char* own : {"each", ""}) {
        setenv("HBFSIM_FAST_LOAD_WAIT", own, 1);
        o = transform(process, nullptr, a3.c_str(), manifest);
        CHECK(o.manifest.value("fast_wait", "") == "wait" && o.manifest.value("fast_load_wait", "") == "each");
        CHECK(o.ptx == each);
    }
    setenv("HBFSIM_FAST_LOAD_WAIT", "together", 1);
    o = transform(process, nullptr, a3.c_str(), manifest);
    CHECK(o.manifest.value("fast_wait", "") == "wait" && o.manifest.value("fast_load_wait", "") == "together");
    unsetenv("HBFSIM_FAST_LOAD_WAIT");
    CHECK(!o.manifest.contains("fast_copy_claims"));
    setenv("HBFSIM_FAST_COPY_CLAIMS", "exposed", 1);
    o = transform(process, nullptr, a3.c_str(), manifest);
    CHECK(o.manifest.value("fast_copy_claims", "") == "exposed");
    unsetenv("HBFSIM_FAST_COPY_CLAIMS");
    // Block frequencies: by the driver's version, or as the environment says.
    CHECK(hbfsim::fast_impl::compiles_block_frequency(
        "NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  595.112.07  Release Build"));
    CHECK(!hbfsim::fast_impl::compiles_block_frequency("NVRM version: NVIDIA UNIX x86_64 Kernel Module  570.133.20  Mon"));
    CHECK(!hbfsim::fast_impl::compiles_block_frequency(""));
    for (const char* on : {"0", "1"}) {
        setenv("HBFSIM_FAST_BLOCK_FREQUENCY", on, 1);
        o = transform(process, nullptr, a1.c_str(), manifest);
        CHECK((o.ptx.find("frequency 1") != std::string::npos) == (*on == '1'));
    }
    unsetenv("HBFSIM_FAST_BLOCK_FREQUENCY");
    // HBFSIM_FAST_CONSUME=settle: the settle rule after the kernel.
    setenv("HBFSIM_FAST_CONSUME", "settle", 1);
    o = transform(process, "settle", a1.c_str(), manifest);
    CHECK(settle_emitted(o));
    CHECK(o.ptx.find("call.uni (%hbfsim_sl_ret), __hbfsim_settle_enter2") == std::string::npos);
    CHECK(!o.manifest.contains("fast_wait"));
    // HBFSIM_FAST_CONSUME=1: the in-kernel wait, or the older consume-point
    // wait where it does not reach.
    setenv("HBFSIM_FAST_CONSUME", "1", 1);
    o = transform(process, nullptr, a3.c_str(), manifest);
    CHECK(o.manifest.value("fast_wait", "") == "wait");
    o = transform(process, nullptr, random.c_str(), manifest);
    CHECK(settle_emitted(o));
    CHECK(o.ptx.find("call.uni (%hbfsim_sl_ret), __hbfsim_settle_enter2") != std::string::npos);
    CHECK(o.manifest.value("fast_wait", "") == "consume");
    CHECK(o.ptx.find("%hbfsim_cw_stall") == std::string::npos);
    // HBFSIM_FAST_CONSUME=slack: the computed-stall variant.
    setenv("HBFSIM_FAST_CONSUME", "slack", 1);
    o = transform(process, nullptr, a3.c_str(), manifest);
    CHECK(settle_emitted(o));
    CHECK(o.ptx.find("%hbfsim_cw_stall") != std::string::npos);
    CHECK(o.manifest.value("fast_wait", "") == "slack");
    setenv("HBFSIM_FAST_CONSUME", "1", 1);
    // It has no meaning for the helper.
    o = transform(process, "helper", a3.c_str(), manifest);
    CHECK(helper_emitted(o));
    CHECK(!o.manifest.contains("fast_wait"));
    unsetenv("HBFSIM_FAST_CONSUME");
    std::remove(manifest.c_str());
    std::puts("fast_impl_plugin: all checks passed");
    return 0;
}