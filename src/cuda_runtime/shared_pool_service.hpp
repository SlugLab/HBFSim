#pragma once

#include "shared_pool_transport.hpp"
#include <chrono>
#include <cuda_runtime_api.h>
#include <sys/prctl.h>
#include <thread>

namespace hbfsim::shared_pool {

// Each context has its own GPU-visible mailboxes. Only host threads update
// the shared tail, so devices need neither coherent peer atomics nor
// synchronized GPU clocks. The optional Unix transport bounds each exchange.
class Service {
    using Mailbox = fast_settle::LinkMailbox;
    Client queue_;
    Mailbox* slots_{};
    void* address_{};
    std::jthread worker_;

    void poll(std::stop_token stop, Link link)
    {
        using namespace std::chrono;
        // A launch that asks while this thread sleeps waits for it, so with other clients the sleep is short and
        // ends on time: by default Linux may add 50 us to it.
        ::prctl(PR_SET_TIMERSLACK, 1UL);
        auto active = steady_clock::now();
        std::atomic_ref peers(slots_[fast_settle::kLinkPeersSlot].pages);
        while (!stop.stop_requested()) {
            const bool shared = queue_.shared();
            peers.store(shared ? 1 : 0, std::memory_order_relaxed);
            for (unsigned i = 0; i < fast_settle::kLaunchSlots; ++i) {
                auto& m = slots_[i];
                std::atomic_ref request(m.pages);
                const auto pages = request.load(std::memory_order_acquire);
                if (!pages) continue;
                active = steady_clock::now();
                const auto duration = queue_.reserve_launch(m.elapsed_ns, pages);
                const auto busy = fast_settle::ps_to_ns(fast_settle::sat_mul64(pages, link.transfer_ps));
                if (duration == 0 || duration < busy) {
                    // Zero is never valid for a nonempty positive-bandwidth transfer.
                    // Wake the GPU with an explicit failure, never a free transfer.
                    std::fputs("HBFSim: shared pool reservation failed\n", stderr);
                    m.duration_ns = 0;
                } else {
                    ++launches;
                    queued_ns += duration - busy;
                    m.duration_ns = duration;
                }
                request.store(0, std::memory_order_release);
            }
            // Do not pin a core through model loading or long GPU waits.
            if (steady_clock::now() - active > milliseconds(1))
                std::this_thread::sleep_for(microseconds(shared ? 5 : 20));
        }
    }

public:
    std::atomic<std::uint64_t> launches{}, queued_ns{};

    Service(const char* path, Link link) : queue_(path, link)
    {
        constexpr auto count = fast_settle::kLinkPeersSlot + 1;
        constexpr auto bytes = sizeof(Mailbox) * count;
        void* p{};
        if (cudaHostAlloc(&p, bytes, cudaHostAllocMapped) != cudaSuccess)
            throw std::runtime_error("cannot allocate shared pool mailboxes");
        slots_ = static_cast<Mailbox*>(p);
        try {
            if (cudaHostGetDevicePointer(&address_, p, 0) != cudaSuccess)
                throw std::runtime_error("cannot map shared pool mailboxes");
            std::fill_n(slots_, count, Mailbox{});
            slots_[fast_settle::kLinkPeersSlot].pages = queue_.shared() ? 1 : 0;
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
