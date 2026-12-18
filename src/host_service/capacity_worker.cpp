#include "capacity_worker.hpp"

#include <future>
#include <stdexcept>

namespace hbfsim::host_service {
namespace {

class ThreadExitHook {
  public:
    ThreadExitHook(CapacityWorkerExitHook hook, void* state) noexcept
        : hook_(hook), state_(state)
    {}

    ~ThreadExitHook()
    {
        if (hook_ != nullptr) {
            hook_(state_);
        }
    }

  private:
    CapacityWorkerExitHook hook_;
    void* state_;
};

}  // namespace

CapacityWorker::CapacityWorker(ControlView control,
                               CapacityPageService& service,
                               std::chrono::microseconds idle_poll,
                               CapacityWorkerStartHook start_hook,
                               void* start_hook_state,
                               CapacityWorkerExitHook exit_hook,
                               void* exit_hook_state)
    : control_(control), service_(service), idle_poll_(idle_poll)
{
    if (!control_.valid() || idle_poll_ <= std::chrono::microseconds::zero()) {
        throw std::invalid_argument("invalid capacity worker configuration");
    }
    slot_count_ = control_.header()->page_capacity;
    std::promise<bool> started;
    auto readiness = started.get_future();
    thread_ = std::jthread(
        [this, start_hook, start_hook_state, exit_hook, exit_hook_state,
         started = std::move(started)](std::stop_token stop) mutable {
            ThreadExitHook cleanup(exit_hook, exit_hook_state);
            const bool ready =
                start_hook == nullptr || start_hook(start_hook_state);
            started.set_value(ready);
            if (ready) {
                run(stop);
            }
            {
                std::lock_guard lock(command_mutex_);
                exited_ = true;
            }
            command_ready_.notify_all();
        });
    if (!readiness.get()) {
        thread_.join();
        throw std::runtime_error("capacity worker startup failed");
    }
}

CapacityWorker::~CapacityWorker()
{
    stop();
}

void CapacityWorker::stop()
{
    stop_with_hook_for_test(nullptr, nullptr);
}

void CapacityWorker::stop_with_hook_for_test(
    CapacityWorkerStopHook after_lock, void* hook_state)
{
    std::lock_guard lifecycle(lifecycle_mutex_);
    if (after_lock != nullptr) {
        after_lock(hook_state);
    }
    if (!thread_.joinable()) {
        return;
    }
    thread_.request_stop();
    idle_condition_.notify_all();
    thread_.join();
}

RequestStatus CapacityWorker::flush()
{
    return service_.flush();
}

RequestStatus CapacityWorker::flush(
    const CapacityPageService::ModelProgram& model_program,
    std::optional<std::uint32_t> range_id)
{
    return service_.flush(model_program, range_id);
}

RequestStatus CapacityWorker::stop_until(
    std::chrono::steady_clock::time_point deadline)
{
    std::unique_lock lifecycle(lifecycle_mutex_);
    if (!thread_.joinable()) return RequestStatus::Ready;
    thread_.request_stop();
    idle_condition_.notify_all();
    std::unique_lock command(command_mutex_);
    if (!command_ready_.wait_until(command, deadline, [&]{return exited_;}))
        return RequestStatus::Timeout;
    command.unlock();
    thread_.join();
    return RequestStatus::Ready;
}

RequestStatus CapacityWorker::flush_until(
    const CapacityPageService::ModelProgram& model_program,
    std::optional<std::uint32_t> range_id,
    std::chrono::steady_clock::time_point deadline)
{
    std::unique_lock lock(command_mutex_);
    if (exited_ || flush_pending_ || flush_running_)
        return RequestStatus::IoError;
    flush_model_ = model_program;
    flush_range_ = range_id;
    flush_result_ = RequestStatus::Pending;
    flush_pending_ = true;
    idle_condition_.notify_all();
    if (!command_ready_.wait_until(lock, deadline, [&]{
            return flush_result_ != RequestStatus::Pending || exited_;
        })) return RequestStatus::Timeout;
    return flush_result_ == RequestStatus::Pending ? RequestStatus::IoError : flush_result_;
}

void CapacityWorker::run(std::stop_token stop)
{
    while (!stop.stop_requested()) {
        CapacityPageService::ModelProgram model;
        std::optional<std::uint32_t> range;
        {
            std::lock_guard lock(command_mutex_);
            if (flush_pending_) {
                model = std::move(flush_model_);
                range = flush_range_;
                flush_pending_ = false;
                flush_running_ = true;
            }
        }
        if (model) {
            RequestStatus result = RequestStatus::IoError;
            try { result = service_.flush(model, range); } catch (...) {}
            {
                std::lock_guard lock(command_mutex_);
                flush_result_ = result;
                flush_running_ = false;
            }
            command_ready_.notify_all();
        }
        bool claimed = false;
        for (std::uint32_t slot = 0;
             slot < slot_count_ && !stop.stop_requested(); ++slot) {
            CapacityHandoff handoff{};
            if (!control_.try_capacity_handoff(slot, handoff)) {
                continue;
            }
            claimed = true;
            CapacityResolveResult resolved{};
            try {
                if (auto* table = service_.obligations()) {
                    const auto origin = table->copy_origin(handoff.ticket,
                                                          handoff.request_id);
                    if (origin) {
                        resolved = service_.resolve(handoff.logical_page,
                                                    handoff.operation, *origin);
                    }
                } else {
                    resolved = service_.resolve(handoff.logical_page,
                                                handoff.operation);
                }
            } catch (...) {
                resolved = {.status = RequestStatus::IoError,
                            .frame_address = 0};
            }
            if (resolved.status == RequestStatus::Pending ||
                resolved.status > RequestStatus::DaemonLost ||
                (resolved.status == RequestStatus::Ready) !=
                    (resolved.frame_address != 0) ||
                !valid_capacity_media_plan(resolved.media) ||
                (resolved.status != RequestStatus::Ready &&
                 resolved.media.flags != CapacityMediaNone)) {
                resolved = {.status = RequestStatus::IoError,
                            .frame_address = 0};
            }
            // A timeout/reclaim may have already completed or reused this
            // generation. Exact ticket/request validation makes that a benign
            // lost race; never write the slot by any other path.
            (void)control_.complete_capacity_handoff(
                handoff.ticket, handoff.request_id, resolved.frame_address,
                resolved.status, resolved.media);
        }
        if (!claimed && !stop.stop_requested()) {
            std::unique_lock lock(idle_mutex_);
            (void)idle_condition_.wait_for(lock, stop, idle_poll_, [] {
                return false;
            });
        }
    }
}

}  // namespace hbfsim::host_service
