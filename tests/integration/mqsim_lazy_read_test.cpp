// Fixed CPU engineering fixture; no physical HBF or wear calibration claim.
#include <hbfsim/mqsim_online.hpp>
#include <hbfsim/profile.hpp>
#include <hbfsim/protocol.hpp>
#include <cstdio>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
std::vector<std::uint64_t> exercise(bool cold)
{
    auto profile = hbfsim::load_profile("configs/profiles/nominal.json");
    profile.page_bytes = 4096;
    profile.channels = profile.dies_per_channel = profile.planes_per_die = 1;
    profile.pages_per_block = 8;
    profile.capacity_bytes = 32ULL * 8 * profile.page_bytes;
    profile.hbm_cache_bytes = profile.page_bytes;
    profile.queue_depth = 1;
    hbfsim::validate_profile(profile);
    hbfsim::MqsimOnlineEngine engine(profile);
    engine.enable_observations();
    std::vector<hbfsim::MqsimObservation> observation_tail;
    std::uint64_t id = 0;
    auto transact = [&](std::uint64_t page, bool write) {
        const auto issued = ++id;
        const hbfsim::HbfRequest request{
            .request_id = issued,
            .sequence = issued,
            .arrival_ns = engine.current_time_ns(),
            .logical_address = page * profile.page_bytes,
            .deadline_ns = 0,
            .bytes = profile.page_bytes,
            .range_id = 1,
            .stream_id = 3, // Nonzero host descriptor identity, not extra MQSim flows.
            .operation = static_cast<std::uint32_t>(write ?
                hbfsim::RequestOperation::Write : hbfsim::RequestOperation::Read),
            .page_generation = issued,
            .flags = 0,
        };
        engine.submit(request);
        const auto result = engine.run_next_completion();
        for (const auto& event : engine.take_observations()) {
            observation_tail.push_back(event);
            if (observation_tail.size() > 8) observation_tail.erase(observation_tail.begin());
        }
        if (!result || result->request_id != issued ||
            result->page_generation != issued ||
            result->status != static_cast<std::uint32_t>(hbfsim::RequestStatus::Ready) ||
            engine.pending() != 0) {
            std::fprintf(stderr, "lazy-read fixture cold=%d request=%llu page=%llu failed\n",
                cold, static_cast<unsigned long long>(issued),
                static_cast<unsigned long long>(page));
            std::fprintf(stderr,
                "completion_present=%d request_id=%llu generation=%u status=%u pending=%zu simulated_now_ns=%llu\n",
                static_cast<int>(static_cast<bool>(result)),
                result ? static_cast<unsigned long long>(result->request_id) : 0ULL,
                result ? result->page_generation : 0U,
                result ? result->status : 0U,
                static_cast<std::size_t>(engine.pending()),
                static_cast<unsigned long long>(engine.current_time_ns()));
            for (const auto& event : observation_tail) {
                std::fprintf(stderr, "adapter_event kind=%u request=%llu arrival=%llu time=%llu modeled_completion=%llu outstanding=%zu\n",
                    static_cast<unsigned>(event.kind),
                    static_cast<unsigned long long>(event.request_id),
                    static_cast<unsigned long long>(event.arrival_ns),
                    static_cast<unsigned long long>(event.time_ns),
                    static_cast<unsigned long long>(event.modeled_completion_ns),
                    event.device_outstanding);
            }
            try {
                const auto next = engine.next_event_ns(); // Existing prepare/query API; no event execution.
                std::fprintf(stderr, "next_event_present=%d next_event_ns=%llu\n",
                    static_cast<int>(static_cast<bool>(next)),
                    next ? static_cast<unsigned long long>(*next) : 0ULL);
            } catch (const std::exception& error) {
                std::fprintf(stderr, "next_event_query_error=%s\n", error.what());
            }
            throw std::runtime_error("missing or invalid completion");
        }
        return result->modeled_ns;
    };
    // Includes LPA0 and both sides of every 8-page block boundary. Cold reads
    // mean preloaded payload; this does not account its historical placement.
    for (std::uint64_t page = 0; page < 144; ++page) transact(page, !cold);
    std::vector<std::uint64_t> update_modeled_latency;
    for (std::uint64_t page = 0; page < 64; ++page)
        update_modeled_latency.push_back(transact(page, true));
    transact(0, false);
    transact(7, false);
    transact(8, false);
    transact(143, false);
    return update_modeled_latency;
}
}
// Arguments select one half of the fixture so each half can be registered
// as its own test: "written" fills the device with user writes first (it
// needs patch 0006, the GC progress fallback), "cold-read" fills it with
// first reads (it also needs patch 0005, lazy-read materialization).  With
// no argument both halves run and their modeled update latencies must agree.
int main(int argc, char** argv)
{
    try {
        if (argc == 2) {
            const std::string_view half(argv[1]);
            if (half != "written" && half != "cold-read") {
                std::fprintf(stderr, "usage: %s [written|cold-read]\n", argv[0]);
                return 2;
            }
            exercise(half == "cold-read");
            std::printf("%s fixture completed\n", argv[1]);
            return 0;
        }
        const auto written = exercise(false);
        const auto preloaded = exercise(true);
        if (written != preloaded) {
            std::fprintf(stderr, "cold/write initialization modeled update latency differs\n");
            return 1;
        }
        std::puts("cold-read and write-initialized fixtures completed; modeled update latency agrees");
        // This test does not measure useful reads, NAND WAF, or initial wear.
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
