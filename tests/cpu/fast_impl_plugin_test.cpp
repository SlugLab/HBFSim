// The PTX pass picks the FAST implementation per module from the environment
// (include/hbfsim/fast_impl.hpp): settle when HBFSIM_FAST_PROFILE names a
// profile settle models, the helper on request, for a profile settle mode
// cannot model or when no profile is named; it records the choice and the
// reason in the pass manifest.
#include <json.hpp>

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
                  const std::string& manifest_path)
{
    if (impl) setenv("HBFSIM_FAST_IMPL", impl, 1); else unsetenv("HBFSIM_FAST_IMPL");
    if (profile) setenv("HBFSIM_FAST_PROFILE", profile, 1); else unsetenv("HBFSIM_FAST_PROFILE");
    std::remove(manifest_path.c_str());
    setenv("HBFSIM_PASS_MANIFEST_PATH", manifest_path.c_str(), 1);
    const nlohmann::json request = {
        {"input", {{"full_ptx", kModule}, {"to_patch_kernel", "choice_kernel"}}}};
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

bool settle_emitted(const Outcome& o)
{
    const auto entry = o.ptx.find(".entry choice_kernel");
    const auto end = o.ptx.find("\n}\n", entry);
    const auto body = o.ptx.substr(entry, end - entry);
    return body.find("__hbfsim_settle_enter") != std::string::npos &&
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
    CHECK(o.ptx.find("__hbfsim_settle_cache, (") != std::string::npos);
    o = transform(process, nullptr, a3.c_str(), manifest);
    CHECK(!o.manifest.contains("fast_cache"));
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
    // Default (HBFSIM_FAST_CONSUME unset): the computed-stall variant.
    CHECK(o.ptx.find("call.uni (%hbfsim_sl_ret), __hbfsim_settle_enter2") != std::string::npos);
    CHECK(o.manifest.value("fast_wait", "") == "slack");
    // HBFSIM_FAST_CONSUME=settle: the settle rule after the kernel.
    setenv("HBFSIM_FAST_CONSUME", "settle", 1);
    o = transform(process, "settle", a1.c_str(), manifest);
    CHECK(settle_emitted(o));
    CHECK(o.ptx.find("call.uni (%hbfsim_sl_ret), __hbfsim_settle_enter2") == std::string::npos);
    CHECK(!o.manifest.contains("fast_wait"));
    // HBFSIM_FAST_CONSUME=1: settle with the consume-point wait.
    setenv("HBFSIM_FAST_CONSUME", "1", 1);
    o = transform(process, nullptr, a3.c_str(), manifest);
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