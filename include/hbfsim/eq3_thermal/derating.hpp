#pragma once
// How the thermal state changes request timing. The thermal observer turns
// the hottest temperature of selected components into a derating level
// (0 = none, 1 = light, 2 = severe, 3 = shutdown; ActivityObserver::advise);
// a derating policy maps that level to the arrival time handed to the media
// model. Policies act before submission only: they never change how the media
// model serves a request once it has arrived.
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace hbfsim::eq3_thermal {

class IDeratingPolicy {
 public:
  virtual ~IDeratingPolicy() = default;
  // Arrival time to submit for a request that asked for requested_arrival_ns
  // while the observer reports the given derating level.
  virtual std::uint64_t arrival_ns(std::uint64_t requested_arrival_ns,
                                   unsigned level) = 0;
};

// Default policy: at level L > 0, consecutive admitted arrivals are at least
// gap_ns[L] apart (a rate limit of one request per gap); at level 0 the
// requested arrival is returned unchanged, so a device below the light
// threshold is only observed.
class MinimumGapDerating final : public IDeratingPolicy {
 public:
  explicit MinimumGapDerating(std::array<std::uint64_t, 4> gap_ns)
      : gap_ns_(gap_ns) {
    if (gap_ns_[0] != 0)
      throw std::invalid_argument("derating gap at level 0 must be 0");
  }
  std::uint64_t arrival_ns(std::uint64_t requested_arrival_ns,
                           unsigned level) override {
    if (level == 0) return requested_arrival_ns;
    level = std::min(level, 3U);
    const auto admitted = std::max(requested_arrival_ns, next_ns_);
    if (admitted > std::numeric_limits<std::uint64_t>::max() - gap_ns_[level])
      throw std::overflow_error("derating arrival overflow");
    next_ns_ = admitted + gap_ns_[level];
    return admitted;
  }
  const std::array<std::uint64_t, 4>& gap_ns() const noexcept { return gap_ns_; }

 private:
  std::array<std::uint64_t, 4> gap_ns_;
  std::uint64_t next_ns_{0};
};

}  // namespace hbfsim::eq3_thermal
