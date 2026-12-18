// The PTX pass has to charge the legacy 16-byte asynchronous copy
//   cp.async.cg.shared.global [dst], [src], 16, src_size;
// as a modeled read at the issue site. Triton's pipelined loads (the fused MoE
// kernels among them) use exactly this form, so without it every such kernel
// is reported unsupported and refused under strict coverage.
//
// The rewrite keeps the instruction and adds, in front of it:
//   - setp.eq src_size, 0 -> branch straight to the copy: a zero-fill lane
//     reads no global memory and is not charged;
//   - setp.ne src_size, 16 -> trap: any other size is not modeled, so it must
//     not run silently;
//   - one call to __hbfsim_resolve for 16 bytes, kind Read, not .uni (lanes
//     may diverge on the size);
// and then the single original cp.async with its source address replaced by
// the resolved one. Forms outside this exact shape stay on the unsupported
// list; ptx_async_copy_coverage_test covers those.

#include "ptx_memory_op.hpp"
#include "transform.hpp"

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
            std::fprintf(stderr, "CHECK failed at line %d: %s\n", __LINE__,   \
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

// Index of the only line equal to want; fails if there is none or several.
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

std::size_t count_containing(const std::vector<std::string>& lines,
                             const std::string& needle)
{
    std::size_t count = 0;
    for (const auto& line : lines) {
        if (line.find(needle) != std::string::npos) {
            ++count;
        }
    }
    return count;
}

// The kernel-side call to the resolver for rewrite number id, as emitted.
std::size_t resolve_call(const std::vector<std::string>& lines,
                         const std::string& id)
{
    const std::string tail = "(%hbfsim_ret_" + id +
                             "), __hbfsim_resolve, (%hbfsim_param_addr_" + id +
                             ", %hbfsim_param_bytes_" + id +
                             ", %hbfsim_param_kind_" + id + ");";
    // Not call.uni: the size register may differ between lanes, so the call
    // can be reached by a divergent subset of the warp.
    return only_line(lines, "call " + tail);
}

void check_charged_copy(const std::vector<std::string>& lines,
                        const std::string& id, const std::string& destination,
                        const std::string& base)
{
    const auto address = "%hbfsim_addr_" + id;
    const auto fault = "%hbfsim_fault_" + id;
    const auto copy_label = "$L__hbfsim_copy_" + id;

    const auto mov = only_line(lines, "mov.b64 " + address + ", " + base + ";");
    const auto zero = only_line(lines, "setp.eq.u32 " + fault + ", %r6, 0;");
    const auto skip = only_line(lines, "@" + fault + " bra " + copy_label + ";");
    const auto other = only_line(lines, "setp.ne.u32 " + fault + ", %r6, 16;");
    const auto trap = only_line(lines, "@" + fault + " trap;");
    const auto bytes = only_line(
        lines, "st.param.b32 [%hbfsim_param_bytes_" + id + "], 16;");
    const auto kind = only_line(
        lines, "st.param.b32 [%hbfsim_param_kind_" + id + "], 0;");
    const auto call = resolve_call(lines, id);
    const auto label = only_line(lines, copy_label + ":");

    // The copy itself: kept once, destination untouched, source resolved.
    std::size_t copy = lines.size();
    std::size_t copies = 0;
    for (std::size_t index = 0; index < lines.size(); ++index) {
        if (lines[index].find("cp.async.cg.shared.global") !=
                std::string::npos &&
            lines[index].find("[" + address + "]") != std::string::npos) {
            copy = index;
            ++copies;
        }
    }
    CHECK(copies == 1);
    CHECK(lines[copy].find(destination) != std::string::npos);
    CHECK(lines[copy].find(base) == std::string::npos);
    CHECK(lines[copy].find("0x10, %r6;") != std::string::npos);

    // The address is set before the zero-size branch, because the zero-fill
    // lane still executes the copy with it.
    CHECK(mov < zero);
    CHECK(zero < skip);
    CHECK(skip < other);
    CHECK(other < trap);
    CHECK(trap < bytes);
    CHECK(trap < kind);
    CHECK(bytes < call);
    CHECK(kind < call);
    CHECK(call < label);
    CHECK(label < copy);
}

void check_parser()
{
    using hbfsim::ptx::AccessKind;
    using hbfsim::ptx::parse_memory_op;

    const auto triton = parse_memory_op(
        "    cp.async.cg.shared.global [ %r5 + 0 ], [ %rd3 + 0 ], 0x10, %r6;");
    CHECK(triton.has_value());
    CHECK(triton->kind == AccessKind::Read);
    CHECK(triton->bytes == 16);
    CHECK(triton->base_register == "%rd3");
    CHECK(triton->offset == 0);
    CHECK(triton->predicate.empty());

    const auto predicated = parse_memory_op(
        "    @%p2 cp.async.cg.shared.global [%r8], [%rd4], 16, %r6;");
    CHECK(predicated.has_value());
    CHECK(predicated->predicate == "@%p2");
    CHECK(predicated->base_register == "%rd4");

    CHECK(parse_memory_op(
        "cp.async.cg.shared.global [%r1], [%rd1], 16, 16;").has_value());

    // Shapes this rewrite does not model stay unparsed, so the unsupported
    // scan still reports them.
    CHECK(!parse_memory_op("cp.async.cg.shared.global [%r1], [%rd1], 16;"));
    CHECK(!parse_memory_op("cp.async.ca.shared.global [%r1], [%rd1], 16, %r2;"));
    CHECK(!parse_memory_op("cp.async.ca.shared.global [%r1], [%rd1], 4, %r2;"));
    CHECK(!parse_memory_op(
        "cp.async.cg.shared.global [%r1], [%rd1+16], 16, %r2;"));
    CHECK(!parse_memory_op(
        "cp.async.cg.shared.global.L2::128B [%r1], [%rd1], 16, %r2;"));
    CHECK(!parse_memory_op("cp.async.commit_group;"));
}

}  // namespace

int main(int argc, char** argv)
{
    check_parser();

#if defined(HBFSIM_TEST_DEVICE_HELPER_PTX)
    hbfsim::ptx::TransformRequest request{};
    request.full_ptx = read_fixture("cp_async_cg_shared_global.ptx");
    const auto result = hbfsim::ptx::transform_ptx(request);

    CHECK(result.modified);
    CHECK(result.coverage.rewritten_instructions == 2);
    for (const auto& opcode : result.coverage.unsupported_opcodes) {
        if (opcode.rfind("cp.async", 0) == 0) {
            std::fprintf(stderr, "cp.async reported unsupported: %s\n",
                         opcode.c_str());
            return 1;
        }
    }

    const auto lines = lines_of(result.output_ptx);
    // Two copies in, two copies out: nothing duplicated, nothing dropped.
    CHECK(count_containing(lines, "cp.async.cg.shared.global") == 2);
    CHECK(count_containing(lines, "), __hbfsim_resolve, (") == 2);
    check_charged_copy(lines, "1", "[ %r5 + 0 ]", "%rd3");
    check_charged_copy(lines, "2", "[ %r8 + 0 ]", "%rd4");

    // The predicated copy keeps its predicate and is skipped as a whole when
    // the predicate is false.
    const auto skip_predicate =
        only_line(lines, "@!%p2 bra $L__hbfsim_skip_2;");
    const auto skip_label = only_line(lines, "$L__hbfsim_skip_2:");
    CHECK(skip_predicate < skip_label);
    CHECK(count_containing(lines, "@%p2 cp.async.cg.shared.global") == 1);

    if (argc > 1 && argv[1][0] != '\0') {
        const auto directory = std::filesystem::temp_directory_path() /
                               ("hbfsim-cp-async-" + std::to_string(::getpid()));
        std::filesystem::create_directories(directory);
        const auto source = directory / "cp_async.ptx";
        const auto cubin = directory / "cp_async.cubin";
        {
            std::ofstream output(source);
            output << result.output_ptx;
            CHECK(output);
        }
        const auto command = std::string{"\""} + argv[1] + "\" -arch=" +
                             kTarget + " \"" + source.string() + "\" -o \"" +
                             cubin.string() + "\"";
        const int status = std::system(command.c_str());
        if (status != 0) {
            std::fprintf(stderr, "ptxas failed (%d); output kept in %s\n",
                         status, source.c_str());
            return 1;
        }
        CHECK(std::filesystem::file_size(cubin) > 0);
        std::filesystem::remove_all(directory);
    } else {
        std::printf("ptxas not given: assembly check skipped\n");
    }
#else
    (void)argc;
    (void)argv;
    std::printf("device helper PTX unavailable: transform checks skipped\n");
#endif
    return 0;
}
