// The coverage record of one gate decision, written for every launch, must be
// the same bytes as before the fast serializer: nlohmann::json's dump() of the
// object below, plus a newline.  Strings with escapes and non-ASCII bytes are
// included; invalid UTF-8 must still be rejected the way nlohmann rejects it.
#include "hbfsim/coverage.hpp"

#include <json.hpp>

#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

int failures = 0;

// The record format as CoverageWriter wrote it before (coverage_writer.cpp
// to_json at 915614f).
std::string reference_line(const hbfsim::GateDecision& decision)
{
    nlohmann::json object = {
        {"allowed", decision.allowed},
        {"module_id", decision.module_id},
        {"kernel", decision.kernel},
        {"ptx_target", decision.ptx_target},
        {"cubin_only", decision.cubin_only},
        {"reason", decision.reason},
        {"operation", decision.operation},
        {"inspected_parameters", decision.inspected_parameters},
        {"parameter_index", decision.parameter_index},
        {"parameter_offset", decision.parameter_offset},
        {"address", decision.address},
        {"range_policy", hbfsim::range_policy_name(decision.range_policy)},
        {"modeled", decision.modeled},
        {"requires_instrumented_execution",
         decision.requires_instrumented_execution},
        {"opaque_unmodeled", decision.opaque_unmodeled},
    };
    if (!decision.graph.empty()) {
        object["graph"] = decision.graph;
        object["graph_kernels"] = decision.graph_kernels;
        object["graph_modeled"] = decision.graph_modeled;
    }
    return object.dump() + '\n';
}

void expect_same(const hbfsim::GateDecision& decision, const std::string& what)
{
    const auto expected = reference_line(decision);
    const auto actual = hbfsim::coverage_record_line(decision);
    if (actual != expected) {
        ++failures;
        std::cerr << "coverage_record_line FAIL (" << what << ")\n  expected: "
                  << expected << "  actual:   " << actual;
    }
}

}  // namespace

int main()
{
    hbfsim::GateDecision plain;
    plain.module_id = "ptx:sha256:0123456789abcdef";
    plain.kernel = "_ZN4vllm3moe10topkGatingILi8ELi128ELi4ELi16ELi64EiEEvPKfPfPT5_Piiiii";
    expect_same(plain, "default allowed decision");

    hbfsim::GateDecision modeled = plain;
    modeled.kernel = "fused_moe_kernel";
    modeled.ptx_target = "sm_120";
    modeled.reason = "allowed";
    modeled.inspected_parameters = 23;
    modeled.parameter_index = 1;
    modeled.parameter_offset = 8;
    modeled.address = 0x7f1234567890ULL;
    modeled.range_policy = hbfsim::RangePolicy::TimingBacked;
    modeled.modeled = true;
    modeled.requires_instrumented_execution = true;
    expect_same(modeled, "modeled decision");
    auto graph = modeled;
    graph.graph = "launch";
    graph.graph_kernels = 972;
    graph.graph_modeled = 96;
    expect_same(graph, "launch of a graph");

    hbfsim::GateDecision denied;
    denied.allowed = false;
    denied.reason = "launch_metadata_unavailable";
    denied.operation = "opaque_pointer_access";
    denied.range_policy = hbfsim::RangePolicy::LegacyStrict;
    denied.cubin_only = true;
    denied.opaque_unmodeled = true;
    denied.address = UINTPTR_MAX;
    denied.parameter_offset = SIZE_MAX;
    expect_same(denied, "denied decision, extreme integers");

    hbfsim::GateDecision escaped;
    escaped.kernel = std::string("quote\" backslash\\ tab\t nl\n cr\r bs\b ff\f ") +
                     std::string("ctl\x01\x1f del\x7f nul") + std::string(1, '\0') + "end";
    escaped.module_id = "/";
    escaped.operation = "";
    expect_same(escaped, "escapes and control bytes");

    hbfsim::GateDecision utf8;
    utf8.kernel = "k\xc3\xa9rnel \xe2\x82\xac";
    expect_same(utf8, "valid UTF-8");

    for (const auto policy :
         {hbfsim::RangePolicy::None, hbfsim::RangePolicy::TimingBacked,
          hbfsim::RangePolicy::LegacyStrict, hbfsim::RangePolicy::CapacityUnbacked}) {
        hbfsim::GateDecision value = plain;
        value.range_policy = policy;
        expect_same(value, std::string("policy ") + hbfsim::range_policy_name(policy));
    }

    std::mt19937_64 random(7);
    for (int i = 0; i < 2000; ++i) {
        hbfsim::GateDecision value;
        const auto text = [&](std::size_t length) {
            std::string s;
            for (std::size_t k = 0; k < length; ++k)
                s.push_back(static_cast<char>(random() % 0x80));
            return s;
        };
        value.allowed = random() & 1;
        value.module_id = text(random() % 40);
        value.kernel = text(random() % 80);
        value.ptx_target = text(random() % 8);
        value.reason = text(random() % 20);
        value.operation = text(random() % 20);
        value.cubin_only = random() & 1;
        value.inspected_parameters = random();
        value.parameter_index = random();
        value.parameter_offset = random();
        value.address = random();
        value.modeled = random() & 1;
        value.opaque_unmodeled = random() & 1;
        value.requires_instrumented_execution = random() & 1;
        expect_same(value, "random ASCII decision " + std::to_string(i));
        if (failures > 5) break;
    }

    hbfsim::GateDecision invalid;
    invalid.kernel = "bad\xff utf8";
    bool reference_threw = false, actual_threw = false;
    try { (void)reference_line(invalid); } catch (const nlohmann::json::exception&) { reference_threw = true; }
    try { (void)hbfsim::coverage_record_line(invalid); } catch (const nlohmann::json::exception&) { actual_threw = true; }
    if (!reference_threw || !actual_threw) {
        ++failures;
        std::cerr << "coverage_record_line FAIL (invalid UTF-8): reference threw "
                  << reference_threw << ", actual threw " << actual_threw << '\n';
    }

    if (failures == 0) std::cout << "coverage_record_line: all checks passed\n";
    return failures == 0 ? 0 : 1;
}
