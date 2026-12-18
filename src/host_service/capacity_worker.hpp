#pragma once

#include "capacity_page_service.hpp"
#include "control_layout.hpp"

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>

namespace hbfsim::host_service {

using CapacityWorkerStopHook = void (*)(void*) noexcept;
using CapacityWorkerStartHook = bool (*)(void*) noexcept;
using CapacityWorkerExitHook = void (*)(void*) noexcept;

// CapacityWorker does not own its ControlView mapping or CapacityPageService.
// Both must outlive the worker. Destruction and stop() synchronously join the
// worker thread, including an in-flight service callback, but do not flush
// dirty pages. An owner requiring persistence must complete a successful
// flush() before teardown. As with ordinary C++ object lifetime, destruction
// must not race calls to stop(), flush(), or other member functions.
class CapacityWorker {
  public:
    CapacityWorker(
        ControlView control, CapacityPageService& service,
        std::chrono::microseconds idle_poll = std::chrono::microseconds(50),
        CapacityWorkerStartHook start_hook = nullptr,
        void* start_hook_state = nullptr,
        CapacityWorkerExitHook exit_hook = nullptr,
        void* exit_hook_state = nullptr);
    ~CapacityWorker();

    CapacityWorker(const CapacityWorker&) = delete;
    CapacityWorker& operator=(const CapacityWorker&) = delete;

    void stop();
    void stop_with_hook_for_test(CapacityWorkerStopHook after_lock,
                                 void* hook_state);
    RequestStatus flush();
    RequestStatus flush(
        const CapacityPageService::ModelProgram& model_program,
        std::optional<std::uint32_t> range_id = std::nullopt);
    RequestStatus stop_until(std::chrono::steady_clock::time_point deadline);
    RequestStatus flush_until(const CapacityPageService::ModelProgram& model_program,
        std::optional<std::uint32_t> range_id,
        std::chrono::steady_clock::time_point deadline);

  private:
    void run(std::stop_token stop);

    ControlView control_;
    CapacityPageService& service_;
    std::uint32_t slot_count_;
    std::chrono::microseconds idle_poll_;
    std::mutex lifecycle_mutex_;
    std::mutex idle_mutex_;
    std::condition_variable_any idle_condition_;
    std::jthread thread_;
    std::mutex command_mutex_;
    std::condition_variable command_ready_;
    bool exited_{false}, flush_pending_{false}, flush_running_{false};
    CapacityPageService::ModelProgram flush_model_;
    std::optional<std::uint32_t> flush_range_;
    RequestStatus flush_result_{RequestStatus::Pending};
};

}  // namespace hbfsim::host_service
