#if defined(HBFSIM_ENABLE_UCIE_BACKEND)
#include "../ucie/private_observer_gate.hpp"
#endif
#include "control_layout.hpp"
#include "request_dispatcher.hpp"
#include "service_clock.hpp"
#if defined(HBFSIM_ENABLE_THERMAL_HOOK)
#include "thermal_hook.hpp"
#endif

#if defined(HBFSIM_ENABLE_UCIE_BACKEND)
#include "ucie_backend_adapter.hpp"
#endif

#include <hbfsim/api.h>
#include <hbfsim/profile.hpp>

#if defined(HBFSIM_ENABLE_MQSIM_RUNTIME)
#include <hbfsim/mqsim_online.hpp>
#endif

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <fcntl.h>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

namespace {

struct Arguments {
    std::string profile;
    std::string report_dir;
    std::string backend{"legacy-hbf"};
    std::string ucie_top_profile;
    std::string ucie_worker;
    std::string ucie_placement_manifest;
    std::string ucie_wait_mode;
    int control_fd{-1};
    int capacity_program_fd{-1};
};

Arguments parse_arguments(int argc, char** argv)
{
    Arguments result;
    for (int index = 1; index < argc; index += 2) {
        if (index + 1 >= argc) {
            throw std::invalid_argument("missing daemon option value");
        }
        const std::string_view option(argv[index]);
        if (option == "--profile") {
            result.profile = argv[index + 1];
        } else if (option == "--report-dir") {
            result.report_dir = argv[index + 1];
        } else if (option == "--backend") {
            result.backend = argv[index + 1];
        } else if (option == "--ucie-top-profile") {
            result.ucie_top_profile = argv[index + 1];
        } else if (option == "--ucie-worker") {
            result.ucie_worker = argv[index + 1];
        } else if (option == "--ucie-placement-manifest") {
            result.ucie_placement_manifest = argv[index + 1];
        } else if (option == "--ucie-wait-mode") {
            result.ucie_wait_mode = argv[index + 1];
        } else if (option == "--capacity-program-fd") {
            std::size_t consumed=0;
            const auto value=std::stoll(argv[index+1], &consumed, 10);
            if (result.capacity_program_fd >= 0 ||
                consumed != std::string(argv[index+1]).size() ||
                value < 0 || value > std::numeric_limits<int>::max())
                throw std::invalid_argument("invalid capacity Program fd");
            result.capacity_program_fd=static_cast<int>(value);
        } else if (option == "--control-fd") {
            std::size_t consumed = 0;
            const auto value = std::stoll(argv[index + 1], &consumed, 10);
            if (consumed != std::string(argv[index + 1]).size() || value < 0 ||
                value > std::numeric_limits<int>::max()) {
                throw std::invalid_argument("invalid control fd");
            }
            result.control_fd = static_cast<int>(value);
        } else {
            throw std::invalid_argument("unknown daemon option");
        }
    }
    if (result.profile.empty() || result.report_dir.empty() ||
        result.control_fd < 0) {
        throw std::invalid_argument("required daemon option is missing");
    }
    if (result.backend == "legacy-hbf") {
        if (!result.ucie_top_profile.empty() || !result.ucie_worker.empty() ||
            !result.ucie_placement_manifest.empty() ||
            !result.ucie_wait_mode.empty()) {
            throw std::invalid_argument("UCIe options require UCIe backend");
        }
    } else if (result.backend == "ucie") {
        if (result.ucie_top_profile.empty() || result.ucie_worker.empty() ||
            result.ucie_placement_manifest.empty() ||
            (result.ucie_wait_mode != "nominal" &&
             result.ucie_wait_mode != "zero")) {
            throw std::invalid_argument("incomplete UCIe daemon options");
        }
    } else {
        throw std::invalid_argument("unknown daemon backend");
    }
    return result;
}

std::uint64_t monotonic_ns()
{
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
}

hbfsim::HbfCompletion unsupported_completion(
    const hbfsim::HbfRequest& request)
{
    return hbfsim::HbfCompletion{
        .request_id = request.request_id,
        .modeled_completion_ns = 0,
        .modeled_ns = 0,
        .service_ns = 0,
        .cache_frame_address = 0,
        .page_generation = request.page_generation,
        .status = static_cast<std::uint32_t>(
            hbfsim::RequestStatus::Unsupported),
        .checksum = 0,
        .reserved = 0,
    };
}

}  // namespace

int main(int argc, char** argv)
{
    void* mapping = MAP_FAILED;
    std::size_t mapping_bytes = 0;
    void* program_mapping=MAP_FAILED;
    std::size_t program_bytes=0;
    int program_fd=-1;
    try {
        const auto arguments = parse_arguments(argc, argv);
        const auto profile = hbfsim::load_profile(arguments.profile);
        if (!std::filesystem::is_directory(arguments.report_dir)) {
            throw std::runtime_error("report directory does not exist");
        }

        struct stat status {};
        if (::fstat(arguments.control_fd, &status) != 0 ||
            !S_ISREG(status.st_mode) ||
            status.st_size <
                static_cast<off_t>(
                    sizeof(hbfsim::host_service::SharedControlHeader))) {
            throw std::runtime_error("invalid control fd size");
        }
        constexpr int required_seals =
            F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL;
        const auto seals = ::fcntl(arguments.control_fd, F_GET_SEALS);
        if (seals < 0 || (seals & required_seals) != required_seals) {
            throw std::runtime_error("control fd is not a sealed memfd");
        }
        mapping_bytes = static_cast<std::size_t>(status.st_size);
        mapping = ::mmap(nullptr, mapping_bytes, PROT_READ | PROT_WRITE,
                         MAP_SHARED, arguments.control_fd, 0);
        if (mapping == MAP_FAILED) {
            throw std::runtime_error("failed to map control fd");
        }

        hbfsim::host_service::ControlView control(mapping, mapping_bytes);
        if (!control.valid()) {
            throw std::runtime_error("invalid control region ABI");
        }
        hbfsim::host_service::CapacityProgramObligationTable program_table;
        auto* programs=static_cast<hbfsim::host_service::CapacityProgramObligationTable*>(nullptr);
        if (arguments.capacity_program_fd >= 0) {
#if !defined(HBFSIM_ENABLE_MQSIM_RUNTIME)
            throw std::invalid_argument("capacity Program protocol requires MQSim");
#endif
            if (arguments.backend != "legacy-hbf" || !control.header()->request_timeout_ns)
                throw std::invalid_argument("unsupported capacity Program backend/deadline");
            program_fd=arguments.capacity_program_fd;
            struct stat program_stat{};
            program_bytes=hbfsim::host_service::CapacityProgramObligationTable::region_bytes(
                control.header()->page_capacity);
            const auto program_seals=::fcntl(program_fd,F_GET_SEALS);
            if (::fstat(program_fd,&program_stat) || !S_ISREG(program_stat.st_mode) ||
                program_stat.st_size!=static_cast<off_t>(program_bytes) ||
                program_seals<0 || (program_seals&required_seals)!=required_seals)
                throw std::invalid_argument("invalid capacity Program mapping");
            program_mapping=::mmap(nullptr,program_bytes,PROT_READ|PROT_WRITE,MAP_SHARED,program_fd,0);
            if (program_mapping==MAP_FAILED) throw std::runtime_error("capacity Program mmap failed");
            program_table={program_mapping,program_bytes};
            if (!program_table.valid() || program_table.capacity()!=control.header()->page_capacity)
                throw std::invalid_argument("capacity Program version/session mismatch");
            programs=&program_table;
        }

#if defined(HBFSIM_ENABLE_MQSIM_RUNTIME)
        std::unique_ptr<hbfsim::MqsimOnlineEngine> engine;
#else
        (void)profile;
        std::deque<hbfsim::HbfCompletion> disabled_completions;
#endif
        std::unique_ptr<hbfsim::host_service::RequestDispatcher> dispatcher;
        std::function<bool()> poll_once;
        std::optional<hbfsim::host_service::ServiceClock> scaled;
        std::optional<hbfsim::host_service::LiveClock> live;
        std::uint64_t round_ns = 0, media_requests = 0;
        bool advanced = false;  // MQSim has reached the horizon of this round
        // HBFSIM_THERMAL_CONFIG selects the thermal hook of the MQSim reference
        // path. A daemon that cannot honour it refuses to start rather than
        // running without the thermal model.
        const char* thermal_config = std::getenv("HBFSIM_THERMAL_CONFIG");
        const bool thermal_requested =
            thermal_config != nullptr && *thermal_config != '\0';
#if defined(HBFSIM_ENABLE_THERMAL_HOOK)
        std::unique_ptr<hbfsim::host_service::ThermalHook> thermal;
#else
        if (thermal_requested) {
            throw std::invalid_argument(
                "HBFSIM_THERMAL_CONFIG needs a daemon built with "
                "HBFSIM_ENABLE_THERMAL and MQSim");
        }
#endif
        if (thermal_requested && arguments.backend != "legacy-hbf") {
            throw std::invalid_argument(
                "HBFSIM_THERMAL_CONFIG is supported on the MQSim backend only");
        }
#if defined(HBFSIM_ENABLE_UCIE_BACKEND)
        std::unique_ptr<hbfsim::host_service::UcieBackendAdapter> ucie;
#endif
        if (arguments.backend == "ucie") {
#if defined(HBFSIM_ENABLE_UCIE_BACKEND)
            if (control.header()->timing_model != HBFSIM_MODEL_REFERENCE &&
                control.header()->timing_model != HBFSIM_MODEL_HYBRID) {
                throw std::invalid_argument("UCIe requires reference or hybrid timing mode");
            }
            const auto wait_mode = arguments.ucie_wait_mode == "zero"
                ? hbfsim::host_service::UcieWaitMode::ZeroInjected
                : hbfsim::host_service::UcieWaitMode::Nominal;
            const auto control_flags = hbfsim::host_service::atomic_load(
                control.header()->reserved0, std::memory_order_acquire);
            if (((control_flags &
                  hbfsim::host_service::kControlZeroInjectedWait) != 0) !=
                (wait_mode == hbfsim::host_service::UcieWaitMode::ZeroInjected)) {
                throw std::invalid_argument("UCIe zero-wait control mismatch");
            }
            ucie = std::make_unique<hbfsim::host_service::UcieBackendAdapter>(
                control, hbfsim::host_service::UcieBackendOptions{
                    .top_profile = arguments.ucie_top_profile,
                    .worker_executable = arguments.ucie_worker,
                    .placement_manifest = arguments.ucie_placement_manifest,
                    .wait_mode = wait_mode,
                });
            hbfsim::host_service::atomic_store(
                control.header()->reserved0,
                control_flags |
                    hbfsim::host_service::kControlCapabilityUcieBackend,
                std::memory_order_release);
            poll_once = [&ucie] { return ucie->poll_once(); };
#else
            throw std::invalid_argument("UCIe backend unavailable in this daemon");
#endif
        } else {
            // Outside UCIe, zero wait is the FAST path's matched control: the
            // device skips its own wait. Reference and hybrid requests wait
            // here, so the bit is not accepted for them.
            const auto requested_flags = hbfsim::host_service::atomic_load(
                control.header()->reserved0, std::memory_order_acquire);
            const auto zero_wait_flag =
                requested_flags & hbfsim::host_service::kControlZeroInjectedWait;
            if (zero_wait_flag != 0 &&
                control.header()->timing_model != HBFSIM_MODEL_FAST) {
                throw std::invalid_argument(
                    "zero wait requires UCIe backend or FAST timing");
            }
#if defined(HBFSIM_ENABLE_MQSIM_RUNTIME)
        // MQSim takes 1.5 s to build for a pool of one stack, 12 s for eight, and
        // FAST sessions send it nothing. For them it is built at the first
        // request that needs it (a capacity miss without HBFSIM_CAPACITY=1).
        const auto media = [&engine, &profile]() -> hbfsim::MqsimOnlineEngine& {
            if (!engine) engine = std::make_unique<hbfsim::MqsimOnlineEngine>(profile);
            return *engine;
        };
        const char* capacity_declared = std::getenv("HBFSIM_CAPACITY");
        const bool fast_only = control.header()->timing_model == HBFSIM_MODEL_FAST &&
            !thermal_requested && programs == nullptr &&
            (capacity_declared == nullptr || std::string_view{capacity_declared} != "1");
        if (!fast_only) (void)media();
        // It starts its objects at the first event (0.2 s for 8,192 banks):
        // do it before the daemon reports ready, not inside the first request.
        if (control.header()->timing_model != HBFSIM_MODEL_FAST)
            (void)media().next_event_ns();
#if defined(HBFSIM_ENABLE_THERMAL_HOOK)
        if (engine) thermal = hbfsim::host_service::ThermalHook::from_environment(*engine);
#endif
        hbfsim::host_service::atomic_store(
            control.header()->reserved0,
            hbfsim::host_service::kControlCapabilityCapacityMedia |
                zero_wait_flag | (requested_flags & hbfsim::control_flags::kHybridQuota),
            std::memory_order_release);
        // free: every poll runs MQSim until it is idle. Its clock then leads the
        // GPU's, a read that comes later starts at that later time, and a queue
        // in front of the device is lost. Only the time of the simulation is
        // meaningful. live and scaled: MQSim follows the GPU clock, at the
        // device's own speed or time_scale times slower.
        const char* service_clock = std::getenv("HBFSIM_COMPREHENSIVE_CLOCK");
        const std::string_view clock_name{service_clock ? service_clock : ""};
        if (clock_name == "scaled") {
            if (fast_only || thermal_requested || programs != nullptr)
                throw std::invalid_argument("HBFSIM_COMPREHENSIVE_CLOCK=scaled is for timing reads of MQSim");
            scaled.emplace(profile.time_scale, 100'000);
        } else if (clock_name == "live") {
            if (fast_only || thermal_requested || programs != nullptr || profile.time_scale != 1)
                throw std::invalid_argument("HBFSIM_COMPREHENSIVE_CLOCK=live is for timing reads of MQSim with time_scale 1");
            const char* ahead = std::getenv("HBFSIM_COMPREHENSIVE_LOOKAHEAD_NS");
            live.emplace(ahead != nullptr && *ahead != 0 ? std::stoull(ahead) : 20'000);
        } else if (!clock_name.empty() && clock_name != "free") {
            throw std::invalid_argument("HBFSIM_COMPREHENSIVE_CLOCK must be free, live or scaled");
        }
        dispatcher = std::make_unique<hbfsim::host_service::RequestDispatcher>(
            control, hbfsim::host_service::RequestDispatcher::Engine{
                         .prepare = [&control,programs](
                                        const hbfsim::HbfRequest& request) {
                             return hbfsim::host_service::prepare_host_dispatch(
                                 control, request, monotonic_ns, [] {
                                     std::this_thread::sleep_for(
                                         std::chrono::microseconds(50));
                                 }, true, programs);
                         },
                         .submit = [&, media](const hbfsim::HbfRequest& request) {
                             auto scheduled = request;
                             if (scaled) {
                                 scaled->observe(request.arrival_ns, monotonic_ns());
                                 scheduled.arrival_ns = scaled->schedule(
                                     request.arrival_ns, media().current_time_ns());
                             } else {
                                 if (live) live->observe(request.arrival_ns, monotonic_ns());
                                 scheduled.arrival_ns = std::max(
                                     scheduled.arrival_ns,
                                     media().current_time_ns());
                             }
                             ++media_requests;
#if defined(HBFSIM_ENABLE_THERMAL_HOOK)
                             if (thermal) {
                                 scheduled = thermal->before_submit(scheduled);
                             }
#endif
                             engine->submit(scheduled);
                         },
                         .run_next_completion = [&] {
                             if (!engine) return std::optional<hbfsim::HbfCompletion>{};
                             if (scaled || live) {
                                 if (!advanced) {
                                     const auto horizon = scaled ? scaled->horizon(round_ns) : live->horizon(monotonic_ns());
                                     engine->advance_to(std::max(horizon, engine->current_time_ns()));
                                     advanced = true;
                                 }
                                 return engine->take_ready();
                             }
                             auto completion = engine->run_next_completion();
#if defined(HBFSIM_ENABLE_THERMAL_HOOK)
                             if (thermal) {
                                 thermal->after_completion();
                             }
#endif
                             return completion;
                         },
                         .finalize = {},
                         .begin_round = [&] { if (scaled || live) { round_ns = monotonic_ns(); advanced = false; } },
                         .bounded = scaled || live,
                         .lookahead_ns = live ? std::optional{live->ahead_ns()} : std::nullopt,
            }, programs);
#else
        dispatcher = std::make_unique<hbfsim::host_service::RequestDispatcher>(
            control, hbfsim::host_service::RequestDispatcher::Engine{
                         .prepare = [&control](
                                        const hbfsim::HbfRequest& request) {
                             auto prepared =
                                 hbfsim::host_service::prepare_host_dispatch(
                                 control, request, monotonic_ns, [] {
                                     std::this_thread::sleep_for(
                                         std::chrono::microseconds(50));
                                 }, false);
                             if (prepared.media_action_count != 0) {
                                 prepared.completion =
                                     unsupported_completion(request);
                                 prepared.media_action_count = 0;
                             }
                             return prepared;
                         },
                         .submit = [&](const hbfsim::HbfRequest& request) {
                             disabled_completions.push_back(
                                 unsupported_completion(request));
                         },
                         .run_next_completion = [&]()
                             -> std::optional<hbfsim::HbfCompletion> {
                             if (disabled_completions.empty()) {
                                 return std::nullopt;
                             }
                             auto completion = disabled_completions.front();
                             disabled_completions.pop_front();
                             return completion;
                         },
            });
#endif
            poll_once = [&dispatcher] { return dispatcher->poll_once(); };
        }

        hbfsim::host_service::atomic_store(
            control.header()->daemon_pid,
            static_cast<std::uint64_t>(::getpid()), std::memory_order_release);
        if (programs) {
            programs->header()->peer_version.store(programs->version);
            programs->header()->peer_session.store(programs->header()->session);
            programs->header()->peer_ready.store(1,std::memory_order_release);
        }
        // The first heartbeat is also the startup-ready publication, so it
        // must remain after timing-engine and dispatcher construction.
        std::jthread heartbeat([&control](std::stop_token stop) {
            auto next = std::chrono::steady_clock::now();
            while (!stop.stop_requested()) {
                hbfsim::host_service::atomic_store(
                    control.header()->heartbeat_ns, monotonic_ns(),
                    std::memory_order_release);
                next += std::chrono::milliseconds(5);
                std::this_thread::sleep_until(next);
            }
        });
#if defined(HBFSIM_ENABLE_UCIE_BACKEND)
        hbfsim::ucie::short_qkv_observer::MappedGate private_gate;
        const auto gate_tick=[&] {
            private_gate.tick(control.header(),[&] {
#if defined(HBFSIM_ENABLE_UCIE_BACKEND)
                if(!ucie)throw std::runtime_error("observer needs actual UCIe backend");
                ucie->write_report(std::filesystem::path(arguments.report_dir)/"short-postgate-backend.json");
#endif
            });
        };
#else
        const auto gate_tick=[] {};
#endif
        const bool adaptive = dispatcher &&
            control.header()->timing_model != HBFSIM_MODEL_FAST;
        std::uint64_t last_progress_ns = 0;
        for (;;) {
            gate_tick();
            bool progressed = false;
            while (poll_once()) {
                progressed = true;
                gate_tick();
            }
            gate_tick();
            if (hbfsim::host_service::atomic_load(
                    control.header()->shutdown, std::memory_order_acquire) !=
                0) {
                break;
            }
            if (progressed) {
                if (adaptive) last_progress_ns = monotonic_ns();
            } else {
                gate_tick();
                const auto pause = live && dispatcher->pending() ? 0   // the next completion is microseconds away
                    : last_progress_ns
                    ? hbfsim::host_service::poll_sleep_ns(monotonic_ns() - last_progress_ns)
                    : 1'000'000;
                if (pause) std::this_thread::sleep_for(std::chrono::nanoseconds(pause));
            }
        }

        heartbeat.request_stop();
        heartbeat.join();
#if defined(HBFSIM_ENABLE_MQSIM_RUNTIME)
        if (engine && (scaled || profile.request_bytes != 0)) {
            const auto hits = engine->page_buffer_hits();
            std::ofstream(std::filesystem::path(arguments.report_dir) / "comprehensive-report.json")
                << "{\"requests\": " << media_requests << ", \"request_bytes\": " << profile.request_unit()
                << ", \"page_bytes\": " << profile.page_bytes << ", \"page_buffer_hits\": " << hits
                << ", \"array_reads\": " << media_requests - hits
                << ", \"time_scale\": " << profile.time_scale
                << ", \"scaled_clock\": " << (scaled ? "true" : "false")
                << ", \"late_requests\": " << (scaled ? scaled->late() : 0)
                << ", \"max_late_ns\": " << (scaled ? scaled->max_late_ns() : 0)
                << ", \"max_delivery_ns\": " << (scaled ? scaled->max_delivery_ns() : 0) << "}\n";
        }
#endif
#if defined(HBFSIM_ENABLE_THERMAL_HOOK)
        if (thermal) {
            thermal->write_report(std::filesystem::path(arguments.report_dir) /
                                  "thermal-report.json");
        }
#endif
#if defined(HBFSIM_ENABLE_UCIE_BACKEND)
        if (ucie) {
            if(private_gate.exported()) {
                std::filesystem::copy_file(std::filesystem::path(arguments.report_dir)/"short-postgate-backend.json",
                    std::filesystem::path(arguments.report_dir)/"ucie-backend-report.json");
            } else ucie->write_report(std::filesystem::path(arguments.report_dir) /
                               "ucie-backend-report.json");
        }
#endif
        ::munmap(mapping, mapping_bytes);
        ::close(arguments.control_fd);
        if(program_mapping!=MAP_FAILED)::munmap(program_mapping,program_bytes);
        if(program_fd>=0)::close(program_fd);
        return 0;
    } catch (const std::exception& error) {
        if(program_mapping!=MAP_FAILED)::munmap(program_mapping,program_bytes);
        if(program_fd>=0)::close(program_fd);
        std::cerr << "hbfsimd: " << error.what() << '\n';
        if (mapping != MAP_FAILED) {
            ::munmap(mapping, mapping_bytes);
        }
        return 2;
    }
}
