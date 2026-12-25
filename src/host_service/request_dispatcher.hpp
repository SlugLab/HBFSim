#pragma once

#include "control_layout.hpp"
#include "capacity_program_obligations.hpp"

#include <array>
#include <functional>
#include <optional>
#include <unordered_map>

namespace hbfsim::host_service {

// A GPU consumer can issue its next dependent read immediately after a
// completion. Keep polling for a short burst, then back off to the idle rate.
constexpr std::uint64_t poll_sleep_ns(std::uint64_t idle_ns) noexcept
{
    if (idle_ns < 100'000) return 0;
    if (idle_ns < 2'000'000) return 25'000;
    return 1'000'000;
}

struct PreparedDispatch {
    HbfCompletion completion{};
    std::array<HbfRequest, 2> media_actions{};
    std::uint32_t media_action_count{0};
    bool fail_all{false};
    std::optional<ProgramObligationKey> obligation;
};

inline constexpr std::uint32_t kRequestFlagExplicitCapacityProgram = 1U << 0;

PreparedDispatch prepare_capacity_media_dispatch(
    const HbfRequest& request, const CapacityHandoffResult& result,
    std::uint64_t service_ns) noexcept;

using DispatchNow = std::function<std::uint64_t()>;
using DispatchWait = std::function<void()>;

PreparedDispatch prepare_host_dispatch(ControlView control,
                                       const HbfRequest& request,
                                       const DispatchNow& now,
                                       const DispatchWait& wait,
                                       bool capacity_media_enabled = true,
                                       CapacityProgramObligationTable* obligations = nullptr) noexcept;

class RequestDispatcher {
public:
    struct Engine {
        std::function<PreparedDispatch(const HbfRequest&)> prepare;
        std::function<void(const HbfRequest&)> submit;
        // nullopt means the engine has no event capable of completing an
        // outstanding request; it is terminal, not a transient not-ready state.
        std::function<std::optional<HbfCompletion>()> run_next_completion;
        // Runs after the timing engine returns an exact completion and before
        // the shared completion slot is published. Capacity mode uses this
        // boundary to wait for the parent-context page service.
        std::function<void(const HbfRequest&, HbfCompletion&)> finalize;
        // Runs before a round takes requests from the ring.
        std::function<void()> begin_round;
        // An engine with a clock: nullopt means that no further completion is
        // due yet, and the round ends.
        bool bounded{false};
        // An engine that may run this far ahead of the GPU. A request it takes
        // later than that after the arrival has waited: the rest counts.
        std::optional<std::uint64_t> lookahead_ns{};
    };

    RequestDispatcher(ControlView control, Engine engine,
                      CapacityProgramObligationTable* obligations = nullptr);

    // Returns true when a request was consumed or a completion was published.
    bool poll_once();
    [[nodiscard]] bool pending() const noexcept { return !groups_by_ticket_.empty(); }

private:
    friend class RequestDispatcherTestAccess;

    struct DispatchGroup {
        HbfRequest original{};
        PreparedDispatch prepared{};
        std::uint32_t next_action{0};
        bool legacy{false};
    };

    [[nodiscard]] std::optional<std::uint64_t> next_engine_id() noexcept;
    bool submit_next(std::uint64_t ticket, DispatchGroup& group);
    bool publish(std::uint64_t ticket, DispatchGroup& group);
    void fail_all() noexcept;
    bool poll_orphan_programs();

    ControlView control_;
    Engine engine_;
    std::unordered_map<std::uint64_t, DispatchGroup> groups_by_ticket_;
    std::unordered_map<std::uint64_t, std::uint64_t> ticket_by_engine_id_;
    std::uint64_t next_engine_id_{1};
    bool engine_ids_exhausted_{false};
    CapacityProgramObligationTable* obligations_{nullptr};
};

}  // namespace hbfsim::host_service
