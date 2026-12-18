// The FAST-path pre-filter emitted by the PTX pass (HBFSIM_FAST_PREFILTER=1).
// Before each rewritten access the pass inserts an inline check that skips the
// call to __hbfsim_resolve when this launch has already marked the access's
// cell (include/hbfsim/fast_prefilter.hpp). The call stays for every other
// case and is no longer .uni, because lanes of one warp may now split between
// skipping and calling. After a call that returned Ready with the helper's
// mark flag, the lane stores the launch epoch into its cell. Without the
// option the emitted code is unchanged.

#include "transform.hpp"

#include <hbfsim/fast_prefilter.hpp>

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include <unistd.h>

#define HBFSIM_STRINGIFY_DETAIL(value) #value
#define HBFSIM_STRINGIFY(value) HBFSIM_STRINGIFY_DETAIL(value)

#if !defined(HBFSIM_TEST_DEVICE_PTX_ARCHITECTURE)
#define HBFSIM_TEST_DEVICE_PTX_ARCHITECTURE 120
#endif

#define CHECK(condition)                                                       \
    do {                                                                       \
        if (!(condition)) {                                                    \
            std::fprintf(stderr, "CHECK failed at line %d: %s\n", __LINE__,     \
                         #condition);                                          \
            std::exit(1);                                                      \
        }                                                                      \
    } while (false)

namespace {

const std::string kTarget =
    "sm_" + std::string{HBFSIM_STRINGIFY(HBFSIM_TEST_DEVICE_PTX_ARCHITECTURE)};

std::string read_fixture(const std::string& name)
{
    std::ifstream input("tests/fixtures/ptx/" + name);
    CHECK(input);
    std::string ptx{std::istreambuf_iterator<char>{input},
                    std::istreambuf_iterator<char>{}};
    const std::string default_target = ".target sm_120";
    if (const auto position = ptx.find(default_target);
        position != std::string::npos) {
        ptx.replace(position, default_target.size(), ".target " + kTarget);
    }
    return ptx;
}

std::vector<std::string> lines_of(const std::string& text)
{
    std::vector<std::string> lines;
    std::istringstream input(text);
    for (std::string line; std::getline(input, line);) {
        const auto first = line.find_first_not_of(" \t");
        lines.push_back(first == std::string::npos ? std::string{}
                                                   : line.substr(first));
    }
    return lines;
}

std::size_t count_containing(const std::vector<std::string>& lines,
                             const std::string& needle)
{
    std::size_t count = 0;
    for (const auto& line : lines) {
        if (line.find(needle) != std::string::npos) ++count;
    }
    return count;
}

std::size_t only_line(const std::vector<std::string>& lines,
                      const std::string& want)
{
    std::size_t found = lines.size();
    std::size_t count = 0;
    for (std::size_t index = 0; index < lines.size(); ++index) {
        if (lines[index] == want) {
            found = index;
            ++count;
        }
    }
    if (count != 1) {
        std::fprintf(stderr, "expected exactly one line '%s', found %zu\n",
                     want.c_str(), count);
        std::exit(1);
    }
    return found;
}

std::size_t only_containing(const std::vector<std::string>& lines,
                            const std::string& needle)
{
    std::size_t found = lines.size();
    std::size_t count = 0;
    for (std::size_t index = 0; index < lines.size(); ++index) {
        if (lines[index].find(needle) != std::string::npos) {
            found = index;
            ++count;
        }
    }
    if (count != 1) {
        std::fprintf(stderr, "expected exactly one line containing '%s', found %zu\n",
                     needle.c_str(), count);
        std::exit(1);
    }
    return found;
}

// Order of the pre-filter, the call and the mark for rewrite number id.
void check_site(const std::vector<std::string>& lines, const std::string& id)
{
    const auto address = "%hbfsim_addr_" + id;
    const auto word = "%hbfsim_pfw_" + id;
    const auto epoch = "%hbfsim_pfe_" + id;
    const auto mark = "%hbfsim_pfm_" + id;
    const auto call_label = "$L__hbfsim_pfcall_" + id;
    const auto done_label = "$L__hbfsim_pfdone_" + id;
    const auto state = "%hbfsim_pfs_" + id;

    const auto mov = only_containing(lines, "mov.b64 " + address + ", ");
    const auto never = only_line(lines, "setp.ne.u64 " + mark + ", " + address +
                                            ", " + address + ";");
    const auto cache = only_line(lines, "ld.global.u64 " + state +
                                            ", [__hbfsim_device_state_cache+16];");
    const auto offset = std::to_string(
        hbfsim::fast_prefilter::kStatePrefilterAddressOffset);
    const auto descriptor = only_containing(lines, "[" + state + "+" + offset + "];");
    const auto gridid = only_line(lines, "mov.u64 " + epoch + ", %gridid;");
    const auto skip = only_line(lines, "@%hbfsim_pfq_" + id + " bra " + done_label + ";");
    const auto call_target = only_line(lines, call_label + ":");
    const auto call = only_containing(lines, "call (%hbfsim_ret_" + id + "), __hbfsim_resolve");
    const auto flag = only_line(lines, "ld.param.b32 %hbfsim_pfr_" + id +
                                           ", [%hbfsim_ret_" + id + "+12];");
    const auto store = only_line(lines, "@" + mark + " st.global.u64 [" + word +
                                            "], " + epoch + ";");
    const auto done = only_line(lines, done_label + ":");
    CHECK(mov < never);
    CHECK(never < cache);
    CHECK(cache < descriptor);
    CHECK(descriptor < gridid);
    CHECK(gridid < skip);
    CHECK(skip < call_target);
    CHECK(call_target < call);
    CHECK(call < flag);
    CHECK(flag < store);
    CHECK(store < done);
    // Every early exit of the check goes to the call, never past it.
    CHECK(count_containing(lines, " bra " + call_label + ";") == 3);
    // The original access follows the pre-filter and uses the address
    // register, which still holds the unresolved address on the skip path.
    bool access_after = false;
    for (std::size_t i = done + 1; i < lines.size() && i < done + 4; ++i) {
        if (lines[i].find("[" + address + "]") != std::string::npos) access_after = true;
    }
    CHECK(access_after);
}

}  // namespace

int main(int argc, char** argv)
{
#if defined(HBFSIM_TEST_DEVICE_HELPER_PTX)
    // Without the option: no pre-filter, uniform calls as before.
    {
        hbfsim::ptx::TransformRequest request{};
        request.full_ptx = read_fixture("supported.ptx");
        const auto result = hbfsim::ptx::transform_ptx(request);
        const auto lines = lines_of(result.output_ptx);
        CHECK(result.modified);
        CHECK(count_containing(lines, "%hbfsim_pf") == 0);
        CHECK(count_containing(lines, "call.uni (%hbfsim_ret_") == 2);
    }
    hbfsim::ptx::TransformRequest request{};
    request.full_ptx = read_fixture("supported.ptx");
    request.fast_prefilter = true;
    const auto result = hbfsim::ptx::transform_ptx(request);
    const auto lines = lines_of(result.output_ptx);
    CHECK(result.modified);
    CHECK(result.coverage.rewritten_instructions == 3);
    CHECK(count_containing(lines, "call.uni (%hbfsim_ret_") == 0);
    CHECK(count_containing(lines, "), __hbfsim_resolve, (") == 3);
    for (const auto* id : {"1", "2", "3"}) check_site(lines, id);
    // The predicated load still skips everything when its predicate is false.
    const auto predicate = only_line(lines, "@!%p1 bra $L__hbfsim_skip_1;");
    const auto cache = only_line(lines, "ld.global.u64 %hbfsim_pfs_1, [__hbfsim_device_state_cache+16];");
    const auto skip_label = only_line(lines, "$L__hbfsim_skip_1:");
    CHECK(predicate < cache);
    CHECK(cache < skip_label);

    // The asynchronous copy: the pre-filter sits after the size checks.
    hbfsim::ptx::TransformRequest copy_request{};
    copy_request.full_ptx = read_fixture("cp_async_cg_shared_global.ptx");
    copy_request.fast_prefilter = true;
    const auto copy = hbfsim::ptx::transform_ptx(copy_request);
    const auto copy_lines = lines_of(copy.output_ptx);
    CHECK(copy.coverage.rewritten_instructions == 2);
    const auto trap = only_line(copy_lines, "@%hbfsim_fault_1 trap;");
    const auto copy_cache = only_line(copy_lines, "ld.global.u64 %hbfsim_pfs_1, [__hbfsim_device_state_cache+16];");
    CHECK(trap < copy_cache);
    check_site(copy_lines, "1");

    if (argc > 1 && argv[1][0] != '\0') {
        const auto directory = std::filesystem::temp_directory_path() /
                               ("hbfsim-prefilter-" + std::to_string(::getpid()));
        std::filesystem::create_directories(directory);
        for (const auto& [name, text] :
             {std::pair{std::string{"supported"}, result.output_ptx},
              std::pair{std::string{"cp_async"}, copy.output_ptx}}) {
            const auto source = directory / (name + ".ptx");
            const auto cubin = directory / (name + ".cubin");
            {
                std::ofstream output(source);
                output << text;
                CHECK(output);
            }
            const auto command = std::string{"\""} + argv[1] + "\" -arch=" +
                                 kTarget + " \"" + source.string() + "\" -o \"" +
                                 cubin.string() + "\"";
            if (std::system(command.c_str()) != 0) {
                std::fprintf(stderr, "ptxas failed; output kept in %s\n", source.c_str());
                return 1;
            }
        }
        std::filesystem::remove_all(directory);
    } else {
        std::printf("ptxas not given: assembly check skipped\n");
    }
    // Hoisted form: the launch-constant part of the check (state cache,
    // generation, descriptor, epoch) runs once at function entry; each site
    // keeps only the cell computation, one load and the compare.
    {
        hbfsim::ptx::TransformRequest hoisted{};
        hoisted.full_ptx = read_fixture("supported.ptx");
        hoisted.fast_prefilter = true;
        hoisted.fast_prefilter_hoist = true;
        const auto out = hbfsim::ptx::transform_ptx(hoisted);
        const auto h = lines_of(out.output_ptx);
        CHECK(out.coverage.rewritten_instructions == 3);
        CHECK(count_containing(h, "call.uni (%hbfsim_ret_") == 0);
        // Counted on the pass's own lines; the appended helper has its own.
        std::size_t cache_loads = 0, epochs = 0;
        for (const auto& line : h) {
            if (line.find("%hbfsim_pf") == std::string::npos) continue;
            if (line.find("[__hbfsim_device_state_cache+16]") != std::string::npos) ++cache_loads;
            if (line.find("%gridid") != std::string::npos) ++epochs;
        }
        CHECK(cache_loads == 1);
        CHECK(epochs == 1);
        const auto entry = only_line(h, "ld.global.u64 %hbfsim_pfk_s, [__hbfsim_device_state_cache+16];");
        const auto epoch = only_line(h, "mov.u64 %hbfsim_pfk_e, %gridid;");
        const auto on = only_containing(h, "setp.ne.u64 %hbfsim_pfk_on, %hbfsim_pfk_d, 0;");
        CHECK(entry < epoch);
        CHECK(entry < on);
        for (const auto* id : {"1", "2", "3"}) {
            const std::string sid{id};
            const auto gate = only_line(h, "@!%hbfsim_pfk_on bra $L__hbfsim_pfcall_" + sid + ";");
            const auto load = only_line(h, "ld.global.u64 %hbfsim_pfv_" + sid + ", [%hbfsim_pfw_" + sid + "];");
            const auto skip = only_line(h, "@%hbfsim_pfq_" + sid + " bra $L__hbfsim_pfdone_" + sid + ";");
            const auto target = only_line(h, "$L__hbfsim_pfcall_" + sid + ":");
            const auto store = only_line(h, "@%hbfsim_pfm_" + sid + " st.global.u64 [%hbfsim_pfw_" + sid + "], %hbfsim_pfk_e;");
            const auto done = only_line(h, "$L__hbfsim_pfdone_" + sid + ":");
            CHECK(on < gate);
            CHECK(gate < load);
            CHECK(load < skip);
            CHECK(skip < target);
            CHECK(target < store);
            CHECK(store < done);
        }
        if (argc > 1 && argv[1][0] != '\0') {
            const auto directory = std::filesystem::temp_directory_path() /
                                   ("hbfsim-prefilter-hoist-" + std::to_string(::getpid()));
            std::filesystem::create_directories(directory);
            const auto source = directory / "hoisted.ptx";
            {
                std::ofstream output(source);
                output << out.output_ptx;
                CHECK(output);
            }
            const auto command = std::string{"\""} + argv[1] + "\" -arch=" + kTarget +
                                 " \"" + source.string() + "\" -o \"" +
                                 (directory / "hoisted.cubin").string() + "\"";
            if (std::system(command.c_str()) != 0) {
                std::fprintf(stderr, "ptxas failed on the hoisted form; kept %s\n", source.c_str());
                return 1;
            }
            std::filesystem::remove_all(directory);
        }
    }
    std::puts("ptx_prefilter_test: PASS");
#else
    (void)argc;
    (void)argv;
    std::printf("device helper PTX unavailable: transform checks skipped\n");
#endif
    return 0;
}