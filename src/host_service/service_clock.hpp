// The clocks of the Comprehensive service (docs/reference/hybrid.md).
// HBFSIM_COMPREHENSIVE_CLOCK=scaled: the media runs time_scale times slower than the GPU, so that the host has
// time_scale times longer to answer a request. MQSim runs in device time and
// never past the moment the GPU has reached.
#pragma once

#include <algorithm>
#include <cstdint>

namespace hbfsim::host_service {

class ServiceClock {
public:
    // margin_ns: time of the GPU clock left to requests that are on their way.
    ServiceClock(std::uint64_t scale, std::uint64_t margin_ns) : scale_(scale), margin_(margin_ns) {}

    // A request stamped arrival_ns by the GPU was taken from the ring at
    // host_ns. The fastest delivery so far gives the offset of the two clocks,
    // so the estimate of the GPU time is never ahead of it.
    void observe(std::uint64_t arrival_ns, std::uint64_t host_ns) noexcept
    {
        const auto lead = static_cast<std::int64_t>(arrival_ns - host_ns);
        lead_ = seen_ ? std::max(lead_, lead) : lead;
        seen_ = true;
        max_delivery_ = std::max(max_delivery_, static_cast<std::uint64_t>(lead_ - lead));
    }
    // Device time that MQSim may reach when the host clock shows host_ns.
    [[nodiscard]] std::uint64_t horizon(std::uint64_t host_ns) const noexcept
    {
        return seen_ ? (host_ns + static_cast<std::uint64_t>(lead_) - margin_) / scale_ : 0;
    }
    // Arrival in device time, not before the current time of MQSim.
    std::uint64_t schedule(std::uint64_t arrival_ns, std::uint64_t now) noexcept
    {
        const auto device = arrival_ns / scale_;
        if (device >= now) return device;
        ++late_;
        max_late_ = std::max(max_late_, now - device);
        return now;
    }
    [[nodiscard]] std::uint64_t late() const noexcept { return late_; }
    [[nodiscard]] std::uint64_t max_late_ns() const noexcept { return max_late_; }
    // Longest way of a request to the host, beyond the fastest one.
    [[nodiscard]] std::uint64_t max_delivery_ns() const noexcept { return max_delivery_; }
    [[nodiscard]] std::uint64_t scale() const noexcept { return scale_; }

private:
    std::uint64_t scale_, margin_;
    std::int64_t lead_{0};
    bool seen_{false};
    std::uint64_t late_{0}, max_late_{0}, max_delivery_{0};
};

// The clock of HBFSIM_COMPREHENSIVE_CLOCK=live: the device runs at its own speed and MQSim stays with the GPU. MQSim may
// run ahead_ns past the GPU, so that a completion is published before its time and the GPU waits for the exact moment.
class LiveClock {
public:
    explicit LiveClock(std::uint64_t ahead_ns) : ahead_(ahead_ns) {}

    // A request stamped arrival_ns by the GPU was taken from the ring at host_ns. The fastest delivery of the last two
    // windows gives the offset of the two clocks: they drift by microseconds per second.
    void observe(std::uint64_t arrival_ns, std::uint64_t host_ns) noexcept
    {
        const auto lead = static_cast<std::int64_t>(arrival_ns - host_ns);
        if (!seen_ || host_ns - window_ >= kWindowNs) {
            previous_ = seen_ ? current_ : lead;
            current_ = lead;
            window_ = host_ns;
            seen_ = true;
        }
        current_ = std::max(current_, lead);
    }
    // Time that MQSim may reach when the host clock shows host_ns.
    [[nodiscard]] std::uint64_t horizon(std::uint64_t host_ns) const noexcept
    {
        return seen_ ? host_ns + static_cast<std::uint64_t>(std::max(current_, previous_)) + ahead_ : 0;
    }
    [[nodiscard]] std::uint64_t ahead_ns() const noexcept { return ahead_; }

private:
    static constexpr std::uint64_t kWindowNs = 20'000'000;
    std::uint64_t ahead_, window_{0};
    std::int64_t current_{0}, previous_{0};
    bool seen_{false};
};

}  // namespace hbfsim::host_service
