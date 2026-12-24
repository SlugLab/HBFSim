#pragma once

// Remembered launch decisions.
//
// The launch gate's full inspection of a launch (module identity, kernel name,
// parameter layout, pass manifest, range check, decision and coverage record)
// costs tens of microseconds, and for one kernel it depends on the launch only
// through the range policy of each pointer argument. A plan keeps, per
// CUfunction, where the pointer arguments are and the decision the full
// inspection reached for each combination of policies seen so far. A later
// launch reads its pointers, looks their policies up in a sorted index and
// reuses the decision.
//
// A plan is valid only for the epoch it was made in. Everything else a
// decision depends on (ranges, module load and unload, aliases, manifests,
// activation and retirement) starts a new epoch; watched environment variables
// are checked by the caller. Plans live in thread-local storage, so using one
// takes no lock. Denials are never remembered.

#include "hbfsim/coverage.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace hbfsim::launch_plan {

inline std::atomic<std::uint64_t>& epoch_word() noexcept
{
    static std::atomic<std::uint64_t> word{1};
    return word;
}
inline std::uint64_t current_epoch() noexcept
{
    return epoch_word().load(std::memory_order_acquire);
}
inline void start_new_epoch() noexcept
{
    epoch_word().fetch_add(1, std::memory_order_acq_rel);
}

// The policy of every address, as CoverageGate computes it from the list of
// registered ranges (the strictest policy of the ranges that contain it), in a
// form searched in O(log ranges).
class RangeIndex {
  public:
    RangeIndex() = default;
    explicit RangeIndex(std::span<const RegisteredRange> ranges)
    {
        std::vector<std::uintptr_t> bounds;
        for (const auto& range : ranges) {
            bounds.push_back(range.begin);
            bounds.push_back(range.end);
        }
        std::ranges::sort(bounds);
        bounds.erase(std::unique(bounds.begin(), bounds.end()), bounds.end());
        for (const auto bound : bounds) {
            auto policy = RangePolicy::None;
            for (const auto& range : ranges)
                if (bound >= range.begin && bound < range.end)
                    policy = stricter_range_policy(policy, range.policy);
            if (policies_.empty() || policies_.back() != policy) {
                begins_.push_back(bound);
                policies_.push_back(policy);
            }
        }
        if (!begins_.empty()) {
            low_ = begins_.front();
            high_ = begins_.back();  // the last piece has no range
        }
    }

    [[nodiscard]] RangePolicy policy(std::uintptr_t address) const noexcept
    {
        if (address < low_ || address >= high_) return RangePolicy::None;
        const auto next = std::ranges::upper_bound(begins_, address);
        return policies_[static_cast<std::size_t>(next - begins_.begin()) - 1];
    }
    [[nodiscard]] bool empty() const noexcept { return begins_.empty(); }

  private:
    std::vector<std::uintptr_t> begins_;
    std::vector<RangePolicy> policies_;
    std::uintptr_t low_{0}, high_{0};
};

// One pointer argument (or proven pointer field of a by-value aggregate).
struct PointerSlot {
    std::uint32_t parameter{0};        // index in the void* argument array
    std::uint32_t parameter_offset{0}; // offset in a packed argument buffer
    std::uint32_t field_offset{0};     // offset inside the parameter
};

struct RememberedDecision {
    std::uint64_t signature{0};
    GateDecision decision;
    // Everything of the coverage record after the address, and the slot whose
    // value is the address (-1: the recorded address is zero).
    CoverageText record;
    int address_slot{-1};
    // The transformed kernel needs its control binding at every launch.
    bool needs_binding{false};
};

class Plan {
  public:
    static constexpr std::size_t kMaximumSlots = 32;
    static constexpr std::size_t kMaximumDecisions = 8;

    // Takes the slots of a launch the full inspection has parsed. False when
    // the kernel has too many pointer arguments to be remembered.
    bool set_slots(const KernelLaunch& launch)
    {
        slots_.clear();
        decisions_.clear();
        for (const auto& parameter : launch.parameters)
            for (const auto& slot : parameter.slots)
                slots_.push_back({static_cast<std::uint32_t>(parameter.index),
                                  static_cast<std::uint32_t>(parameter.offset),
                                  static_cast<std::uint32_t>(slot.offset)});
        usable_ = slots_.size() <= kMaximumSlots;
        return usable_;
    }

    // Policies of the pointers of one launch, two bits each. False when an
    // argument cannot be read; values[] then is incomplete.
    template <typename Read>
    bool signature(const RangeIndex& ranges, Read read, std::uint64_t& result,
                   std::uintptr_t (&values)[kMaximumSlots]) const noexcept
    {
        std::uint64_t bits = 0;
        for (std::size_t index = 0; index < slots_.size(); ++index) {
            if (!read(slots_[index], values[index])) return false;
            bits |= static_cast<std::uint64_t>(ranges.policy(values[index]))
                    << (2 * index);
        }
        result = bits;
        return true;
    }

    [[nodiscard]] RememberedDecision* find(
        std::uint64_t signature,
        const std::uintptr_t (&values)[kMaximumSlots]) noexcept
    {
        for (auto& entry : decisions_) {
            if (entry.signature != signature) continue;
            if (entry.address_slot >= 0)
                entry.decision.address = values[entry.address_slot];
            return &entry;
        }
        return nullptr;
    }

    // Remembers an allowed decision. The address must be one of the values
    // (its slot is found by parameter and offset) or zero.
    bool remember(std::uint64_t signature,
                  const std::uintptr_t (&values)[kMaximumSlots],
                  const GateDecision& decision)
    {
        if (!usable_ || !decision.allowed ||
            decisions_.size() >= kMaximumDecisions)
            return false;
        RememberedDecision entry{.signature = signature, .decision = decision};
        if (decision.address != 0) {
            for (std::size_t index = 0; index < slots_.size(); ++index)
                if (slots_[index].parameter == decision.parameter_index &&
                    slots_[index].parameter_offset + slots_[index].field_offset ==
                        decision.parameter_offset &&
                    values[index] == decision.address)
                    entry.address_slot = static_cast<int>(index);
            if (entry.address_slot < 0) return false;
        }
        entry.needs_binding = decision.requires_instrumented_execution ||
                              (decision.modeled && decision.address != 0);
        entry.record.tail = coverage_record_tail(decision);
        decisions_.push_back(std::move(entry));
        return true;
    }

    [[nodiscard]] bool usable() const noexcept { return usable_; }
    [[nodiscard]] std::span<const PointerSlot> slots() const noexcept { return slots_; }

  private:
    std::vector<PointerSlot> slots_;
    std::vector<RememberedDecision> decisions_;
    bool usable_{false};
};

}  // namespace hbfsim::launch_plan
