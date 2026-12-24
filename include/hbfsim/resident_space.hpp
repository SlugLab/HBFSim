#pragma once

// Resident capacity space: a read-only file as a range of device addresses
// larger than GPU memory, with a bounded pool of HBM frames mapped at the
// logical addresses themselves.
//
// include/hbfsim/fast_capacity.hpp translates every load through a page table
// because it cannot know which pages a kernel will read. When the caller does
// know (the router's result names the experts of a mixture-of-experts
// layer), the frames can be mapped at the logical addresses before the launch:
// the kernel then needs no translation, the FAST pass treats the range like
// ordinary registered memory, and the modeled time is the one of every other
// timing range. A read outside the chunks the caller asked for faults; it
// never returns wrong bytes.
//
// This header is the bookkeeping only (no CUDA): which chunk is in which
// frame, and which frame a missing chunk takes (least recently requested).
// The engine is src/cuda_runtime/resident_space.cpp.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace hbfsim::resident_space {

inline constexpr std::uint32_t kNone = 0xffffffffU;

struct Fill {
    std::uint32_t chunk;
    std::uint32_t frame;
    std::uint32_t victim;  // chunk that leaves the frame, or kNone
};

struct Plan {
    bool ok{false};
    std::uint64_t requested{0};  // distinct chunks asked for
    std::uint64_t hits{0};
    std::vector<Fill> fills;     // ascending chunk order
};

// Chunks covered by byte spans, ascending and distinct. nullopt when a span is
// empty or leaves [0, bytes).
struct Span {
    std::uint64_t offset;
    std::uint64_t bytes;
};
inline std::optional<std::vector<std::uint32_t>> chunks_of(const Span* spans, std::size_t count,
                                                           std::uint64_t bytes,
                                                           std::uint64_t chunk_bytes)
{
    std::vector<std::uint32_t> out;
    for (std::size_t i = 0; i < count; ++i) {
        const auto& s = spans[i];
        if (s.bytes == 0 || s.offset >= bytes || s.bytes > bytes - s.offset) return std::nullopt;
        const auto last = (s.offset + s.bytes - 1) / chunk_bytes;
        for (auto c = s.offset / chunk_bytes; c <= last; ++c) {
            out.push_back(static_cast<std::uint32_t>(c));
        }
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

class ChunkTable {
  public:
    ChunkTable(std::uint32_t chunks, std::uint32_t frames)
        : frame_of_(chunks, kNone), chunk_of_(frames, kNone), next_(frames + 1), prev_(frames + 1)
    {
        // Circular list with a sentinel: front = next victim. Free frames start
        // at the front in frame order.
        for (std::uint32_t i = 0; i <= frames; ++i) {
            next_[i] = i == frames ? 0 : i + 1;
            prev_[i] = i == 0 ? frames : i - 1;
        }
    }

    // Makes the chunks (ascending, distinct) resident. A request larger than
    // the pool changes nothing and fails. No chunk of the request is evicted.
    Plan request(const std::vector<std::uint32_t>& chunks)
    {
        Plan plan;
        plan.requested = chunks.size();
        if (chunks.size() > chunk_of_.size()) return plan;
        for (const auto c : chunks) {
            if (c >= frame_of_.size()) return plan;
        }
        for (const auto c : chunks) {
            if (frame_of_[c] != kNone) {
                ++plan.hits;
                use(frame_of_[c]);
            }
        }
        for (const auto c : chunks) {
            if (frame_of_[c] != kNone) continue;
            const auto frame = next_[sentinel()];  // least recently requested
            const auto victim = chunk_of_[frame];
            if (victim != kNone) {
                frame_of_[victim] = kNone;
                --resident_;
            }
            chunk_of_[frame] = c;
            frame_of_[c] = frame;
            ++resident_;
            use(frame);
            plan.fills.push_back({c, frame, victim});
        }
        plan.ok = true;
        return plan;
    }

    // Forget a chunk whose fill failed: its frame becomes the next victim.
    void drop(std::uint32_t chunk)
    {
        const auto frame = chunk < frame_of_.size() ? frame_of_[chunk] : kNone;
        if (frame == kNone) return;
        frame_of_[chunk] = kNone;
        chunk_of_[frame] = kNone;
        --resident_;
        unlink(frame);
        link_after(sentinel(), frame);
    }

    [[nodiscard]] std::uint32_t frame_of(std::uint32_t chunk) const { return frame_of_.at(chunk); }
    [[nodiscard]] std::uint64_t resident() const noexcept { return resident_; }
    [[nodiscard]] std::uint32_t frames() const noexcept
    {
        return static_cast<std::uint32_t>(chunk_of_.size());
    }

  private:
    [[nodiscard]] std::uint32_t sentinel() const noexcept { return frames(); }
    void unlink(std::uint32_t f)
    {
        next_[prev_[f]] = next_[f];
        prev_[next_[f]] = prev_[f];
    }
    void link_after(std::uint32_t at, std::uint32_t f)
    {
        next_[f] = next_[at];
        prev_[f] = at;
        prev_[next_[at]] = f;
        next_[at] = f;
    }
    void use(std::uint32_t f)
    {
        unlink(f);
        link_after(prev_[sentinel()], f);
    }

    std::vector<std::uint32_t> frame_of_;
    std::vector<std::uint32_t> chunk_of_;
    std::vector<std::uint32_t> next_, prev_;
    std::uint64_t resident_{0};
};

}  // namespace hbfsim::resident_space
