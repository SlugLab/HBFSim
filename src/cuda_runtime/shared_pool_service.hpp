#pragma once

#include "shared_pool.hpp"
#include <chrono>
#include <cuda_runtime_api.h>
#include <thread>

namespace hbfsim::shared_pool {

// Each context has its own GPU-visible mailboxes. Only host threads update
// the shared tail, so devices need neither coherent peer atomics nor
// synchronized GPU clocks. The collector does not call CUDA or wait for I/O.
class Service {
    using Mailbox = fast_settle::LinkMailbox;
    Queue queue_;
    Mailbox* slots_{};
    void* address_{};
    std::jthread worker_;

    void poll(std::stop_token stop, Link link)
    {
        using namespace std::chrono;
        auto active = steady_clock::now();
        while (!stop.stop_requested()) {
            for (unsigned i = 0; i < fast_settle::kLaunchSlots; ++i) {
                auto& m = slots_[i];
                std::atomic_ref request(m.pages);
                const auto pages = request.load(std::memory_order_acquire);
                if (!pages) continue;
                active = steady_clock::now();
                const std::uint64_t now = duration_cast<nanoseconds>(active.time_since_epoch()).count();
                const auto elapsed = std::min(now, m.elapsed_ns);
                const auto duration = queue_.reserve(now - elapsed, pages);
                const auto busy = fast_settle::ps_to_ns(fast_settle::sat_mul64(pages, link.transfer_ps));
                ++launches;
                queued_ns += duration - busy;
                m.duration_ns = duration;
                request.store(0, std::memory_order_release);
            }
            // Do not pin a core through model loading or long GPU waits.
            if (steady_clock::now() - active > milliseconds(1))
                std::this_thread::sleep_for(microseconds(20));
        }
    }

public:
    std::atomic<std::uint64_t> launches{}, queued_ns{};

    Service(const char* path, Link link) : queue_(path, link)
    {
        constexpr auto bytes = sizeof(Mailbox) * fast_settle::kLaunchSlots;
        void* p{};
        if (cudaHostAlloc(&p, bytes, cudaHostAllocMapped) != cudaSuccess)
            throw std::runtime_error("cannot allocate shared pool mailboxes");
        slots_ = static_cast<Mailbox*>(p);
        try {
            if (cudaHostGetDevicePointer(&address_, p, 0) != cudaSuccess)
                throw std::runtime_error("cannot map shared pool mailboxes");
            std::fill_n(slots_, fast_settle::kLaunchSlots, Mailbox{});
            worker_ = std::jthread([this, link](std::stop_token stop) { poll(stop, link); });
        } catch (...) {
            cudaFreeHost(p);
            throw;
        }
    }

    ~Service()
    {
        worker_.request_stop();
        worker_.join();
        cudaFreeHost(slots_);
    }

    bool bind(std::uintptr_t area) const
    {
        const auto offset = offsetof(fast_settle::Area, totals) +
                            offsetof(fast_settle::Totals, shared_mailboxes);
        return cudaMemcpy(reinterpret_cast<void*>(area + offset), &address_,
                          sizeof(address_), cudaMemcpyHostToDevice) == cudaSuccess;
    }
};

} // namespace hbfsim::shared_pool
