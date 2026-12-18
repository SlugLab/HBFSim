// Fixed production-route negative. No victim-selection mirror or fake completion.
#include <hbfsim/mqsim_online.hpp>
#include <hbfsim/profile.hpp>
#include <hbfsim/protocol.hpp>
#include <cstdio>
#include <stdexcept>
#include <string>

int main()
{
    try {
        auto profile = hbfsim::load_profile("configs/profiles/nominal.json");
        profile.page_bytes = 4096;
        profile.channels = profile.dies_per_channel = profile.planes_per_die = 1;
        profile.pages_per_block = 8;
        profile.capacity_bytes = 32ULL * 8 * profile.page_bytes;
        profile.hbm_cache_bytes = profile.page_bytes;
        profile.queue_depth = 1;
        hbfsim::validate_profile(profile);
        hbfsim::MqsimOnlineEngine engine(profile);
        for (std::uint64_t issued = 1; issued <= 161; ++issued) {
            const hbfsim::HbfRequest request{
                .request_id = issued,
                .sequence = issued,
                .arrival_ns = engine.current_time_ns(),
                .logical_address = (issued - 1) * profile.page_bytes,
                .deadline_ns = 0,
                .bytes = profile.page_bytes,
                .range_id = 1,
                .stream_id = 3,
                .operation = static_cast<std::uint32_t>(hbfsim::RequestOperation::Write),
                .page_generation = issued,
                .flags = 0,
            };
            engine.submit(request);
            const auto result = engine.run_next_completion();
            if (issued <= 160) {
                if (!result || result->request_id != issued ||
                    result->page_generation != issued ||
                    result->status != static_cast<std::uint32_t>(hbfsim::RequestStatus::Ready) ||
                    engine.pending() != 0)
                    throw std::runtime_error("unique-write prefix must complete through actual callback");
            } else {
                if (result || engine.pending() != 1)
                    throw std::runtime_error("no-eligible branch must retain actual pending request without synthetic Ready");
                bool original_no_future_event = false;
                try {
                    (void)engine.next_event_ns();
                } catch (const std::logic_error& error) {
                    original_no_future_event = std::string(error.what()) == "pending MQSim request has no future event";
                }
                if (!original_no_future_event)
                    throw std::runtime_error("no-eligible branch must preserve original no-future-event error");
                std::puts("NO_ELIGIBLE_VICTIM_ORIGINAL_PENDING_FAILURE_PRESERVED: first160 actual Ready;161 pending1 with original no-future-event");
            }
        }
        // Return0 means this negative expectation held, not that request161 ran.
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
