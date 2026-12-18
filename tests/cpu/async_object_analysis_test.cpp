#include "async_object_analysis.hpp"
#include "ptx_ir.hpp"

#include <stdexcept>
#include <string>

namespace {

void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

hbfsim::ptx::AsyncObjectPlan analyze(const std::string& body,
                                     std::uint32_t budget = 64)
{
    const auto module = hbfsim::ptx::parse_module(
        ".version 9.0\n.target sm_120\n.address_size 64\n"
        ".visible .entry kernel() {\n" + body + "\nret;\n}\n");
    return hbfsim::ptx::analyze_async_objects(
        module.function("kernel"), {.maximum_live_objects = budget});
}

bool has_reason(const hbfsim::ptx::AsyncObjectPlan& plan,
                const std::string& reason)
{
    for (const auto& [id, value] : plan.rejection_reasons) {
        (void)id;
        if (value == reason) return true;
    }
    return false;
}

const std::string prefix = R"ptx(
.reg .b64 %rd<16>;
.reg .b32 %r<16>;
.reg .pred %p<4>;
ld.param.u64 %rd1, [descriptor];
fence.proxy.tensormap::generic.acquire.gpu [%rd1], 128;
mbarrier.init.shared::cta.b64 [%rd3], 1;
)ptx";

}  // namespace

int main()
{
    auto valid = analyze(prefix + R"ptx(
mbarrier.arrive.expect_tx.shared::cta.b64 %rd4, [%rd3], 64;
cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes
    [%rd2], [%rd1, {%r1, %r2}], [%rd3];
mbarrier.test_wait.shared::cta.b64 %p1, [%rd3], %rd4;
)ptx");
    require(valid.exact_safe() && valid.maximum_live_objects == 1 &&
                valid.tma_instruction_ids.size() == 1 &&
                valid.descriptor_generations.size() == 1,
            "valid TMA lifetime was rejected");

    auto unknown = analyze(R"ptx(
.reg .b64 %rd<8>;
.reg .b32 %r<4>;
mbarrier.init.shared::cta.b64 [%rd3], 1;
cp.async.bulk.tensor.1d.shared::cta.global.tile.mbarrier::complete_tx::bytes
    [%rd2], [%rd1, {%r1}], [%rd3];
mbarrier.test_wait.shared::cta.b64 %p1, [%rd3], %rd4;
)ptx");
    require(has_reason(unknown, "unknown_tensormap"),
            "unknown TensorMap was accepted");

    auto missing_fence = analyze(prefix + R"ptx(
tensormap.replace.tile.global_address.global.b1024.b64 [%rd1], %rd9;
cp.async.bulk.tensor.1d.shared::cta.global.tile.mbarrier::complete_tx::bytes
    [%rd2], [%rd1, {%r1}], [%rd3];
mbarrier.test_wait.shared::cta.b64 %p1, [%rd3], %rd4;
)ptx");
    require(has_reason(missing_fence, "tensormap_fence_missing"),
            "unfenced TensorMap replacement was accepted");

    auto stale = analyze(prefix + R"ptx(
mov.b64 %rd8, %rd1;
tensormap.replace.tile.global_address.global.b1024.b64 [%rd1], %rd9;
fence.proxy.tensormap::generic.acquire.gpu [%rd1], 128;
cp.async.bulk.tensor.1d.shared::cta.global.tile.mbarrier::complete_tx::bytes
    [%rd2], [%rd8, {%r1}], [%rd3];
mbarrier.test_wait.shared::cta.b64 %p1, [%rd3], %rd4;
)ptx");
    require(has_reason(stale, "stale_tensormap_generation"),
            "stale descriptor alias was accepted");

    auto unbalanced = analyze(R"ptx(
.reg .b64 %rd<8>;
.reg .b32 %r<4>;
ld.param.u64 %rd1, [descriptor];
fence.proxy.tensormap::generic.acquire.gpu [%rd1], 128;
cp.async.bulk.tensor.1d.global.shared::cta.tile.bulk_group
    [%rd1, {%r1}], [%rd2];
cp.async.bulk.commit_group;
)ptx");
    require(has_reason(unbalanced, "bulk_group_unbalanced"),
            "unbalanced bulk group was accepted");

    auto balanced = analyze(R"ptx(
.reg .b64 %rd<8>;
.reg .b32 %r<4>;
ld.param.u64 %rd1, [descriptor];
fence.proxy.tensormap::generic.acquire.gpu [%rd1], 128;
cp.async.bulk.tensor.1d.global.shared::cta.tile.bulk_group
    [%rd1, {%r1}], [%rd2];
cp.async.bulk.commit_group;
cp.async.bulk.wait_group.read 0;
cp.async.bulk.wait_group 0;
)ptx");
    require(balanced.exact_safe(), "balanced bulk group was rejected");

    auto multicast = analyze(prefix + R"ptx(
cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster
    [%rd2], [%rd1, {%r1, %r2}], [%rd3], 0x15;
mbarrier.test_wait.shared::cta.b64 %p1, [%rd3], %rd4;
)ptx");
    require(multicast.exact_safe() &&
                multicast.multicast_targets.begin()->second ==
                    std::set<std::uint32_t>({0, 2, 4}),
            "multicast target keys differ");

    auto budget = analyze(prefix + R"ptx(
cp.async.bulk.tensor.1d.shared::cta.global.tile.mbarrier::complete_tx::bytes
    [%rd2], [%rd1, {%r1}], [%rd3];
)ptx", 0);
    require(has_reason(budget, "async_object_budget_exceeded"),
            "async object budget excess was accepted");

    auto phase = analyze(prefix + R"ptx(
cp.async.bulk.tensor.1d.shared::cta.global.tile.mbarrier::complete_tx::bytes
    [%rd2], [%rd1, {%r1}], [%rd3];
mbarrier.inval.shared::cta.b64 [%rd3];
)ptx");
    require(has_reason(phase, "ambiguous_mbarrier_phase"),
            "live barrier invalidation was accepted");
    // The plan is computed by one linear walk over the instructions, so it is
    // only valid for straight-line async code. A branch whose span covers an
    // async object operation (issue, commit, wait_group, arrive, init, inval,
    // TensorMap update) can run that operation zero or several times, which
    // the static token and group tables cannot represent. Such kernels must
    // be refused, not modeled with a wrong group table.
    auto issue_loop = analyze(prefix + R"ptx(
$L_loop:
mbarrier.arrive.expect_tx.shared::cta.b64 %rd4, [%rd3], 64;
cp.async.bulk.tensor.1d.shared::cta.global.tile.mbarrier::complete_tx::bytes
    [%rd2], [%rd1, {%r1}], [%rd3];
mbarrier.test_wait.shared::cta.b64 %p1, [%rd3], %rd4;
@%p2 bra $L_loop;
)ptx");
    require(has_reason(issue_loop, "async_control_flow_unsupported"),
            "TMA issue inside a loop was accepted");

    auto skipped_issue = analyze(prefix + R"ptx(
@%p2 bra $L_skip;
cp.async.bulk.tensor.1d.shared::cta.global.tile.mbarrier::complete_tx::bytes
    [%rd2], [%rd1, {%r1}], [%rd3];
$L_skip:
mbarrier.test_wait.shared::cta.b64 %p1, [%rd3], %rd4;
)ptx");
    require(has_reason(skipped_issue, "async_control_flow_unsupported"),
            "conditionally skipped TMA issue was accepted");

    auto conditional_commit = analyze(R"ptx(
.reg .b64 %rd<8>;
.reg .b32 %r<4>;
.reg .pred %p<4>;
ld.param.u64 %rd1, [descriptor];
fence.proxy.tensormap::generic.acquire.gpu [%rd1], 128;
cp.async.bulk.tensor.1d.global.shared::cta.tile.bulk_group
    [%rd1, {%r1}], [%rd2];
@%p2 bra $L_skip;
cp.async.bulk.commit_group;
$L_skip:
cp.async.bulk.wait_group 0;
)ptx");
    require(has_reason(conditional_commit, "async_control_flow_unsupported"),
            "conditionally skipped bulk commit was accepted");

    // A spin loop around the barrier wait alone repeats only the poll. The
    // conjunctive poll stays correct when it is repeated, so this common
    // shape is accepted.
    auto spin_wait = analyze(prefix + R"ptx(
mbarrier.arrive.expect_tx.shared::cta.b64 %rd4, [%rd3], 64;
cp.async.bulk.tensor.1d.shared::cta.global.tile.mbarrier::complete_tx::bytes
    [%rd2], [%rd1, {%r1}], [%rd3];
$L_wait:
mbarrier.try_wait.shared::cta.b64 %p1, [%rd3], %rd4;
@!%p1 bra $L_wait;
)ptx");
    require(spin_wait.exact_safe(), "spin loop around try_wait was rejected");

    // A forward branch over ordinary code only does not change which async
    // operations execute.
    auto plain_branch = analyze(prefix + R"ptx(
@%p2 bra $L_plain;
add.s32 %r5, %r5, 1;
$L_plain:
mbarrier.arrive.expect_tx.shared::cta.b64 %rd4, [%rd3], 64;
cp.async.bulk.tensor.1d.shared::cta.global.tile.mbarrier::complete_tx::bytes
    [%rd2], [%rd1, {%r1}], [%rd3];
mbarrier.test_wait.shared::cta.b64 %p1, [%rd3], %rd4;
)ptx");
    require(plain_branch.exact_safe(),
            "forward branch over plain code was rejected");

    // A spin loop that also re-arms the barrier is not a pure poll.
    auto rearm_loop = analyze(prefix + R"ptx(
mbarrier.arrive.expect_tx.shared::cta.b64 %rd4, [%rd3], 64;
cp.async.bulk.tensor.1d.shared::cta.global.tile.mbarrier::complete_tx::bytes
    [%rd2], [%rd1, {%r1}], [%rd3];
$L_wait:
mbarrier.arrive.shared::cta.b64 %rd5, [%rd3];
mbarrier.try_wait.shared::cta.b64 %p1, [%rd3], %rd4;
@!%p1 bra $L_wait;
)ptx");
    require(has_reason(rearm_loop, "async_control_flow_unsupported"),
            "loop that re-arrives on the barrier was accepted");

    // A predicated early exit can leave issued copies without their wait.
    auto early_exit = analyze(prefix + R"ptx(
mbarrier.arrive.expect_tx.shared::cta.b64 %rd4, [%rd3], 64;
cp.async.bulk.tensor.1d.shared::cta.global.tile.mbarrier::complete_tx::bytes
    [%rd2], [%rd1, {%r1}], [%rd3];
@%p2 ret;
mbarrier.test_wait.shared::cta.b64 %p1, [%rd3], %rd4;
)ptx");
    require(has_reason(early_exit, "async_control_flow_unsupported"),
            "predicated return after a TMA issue was accepted");
    return 0;
}
