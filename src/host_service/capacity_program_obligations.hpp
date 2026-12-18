#pragma once

#include <hbfsim/protocol.hpp>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <optional>

namespace hbfsim::host_service {

struct ResolveOrigin {
    std::uint64_t session{}, ticket{}, request_id{}, page_generation{};
};
struct ProgramObligationKey {
    std::uint64_t session{}, sequence{};
    std::uint32_t slot{};
    bool operator==(const ProgramObligationKey&) const = default;
};
enum class ProgramState : std::uint64_t {
    Free, Reserved, Committed, Submitted, Acked, UnknownFailed
};
enum class ProgramFailure : std::uint64_t {
    None, SubmitAmbiguous, BackendFailure, Identity, Deadline, PeerLost
};

// All concurrently accessed words are lock-free atomics, including words
// copied by a reader while a previous generation is being reclaimed.
static_assert(std::atomic<std::uint64_t>::is_always_lock_free);
struct alignas(64) ProgramOriginAttachment {
    std::atomic<std::uint64_t> session{}, ticket{}, request{}, generation{};
    std::atomic<std::uint64_t> publication{};
};
struct alignas(64) ProgramObligationRecord {
    std::atomic<std::uint64_t> state{}, sequence{}, session{};
    std::atomic<std::uint64_t> ticket{}, request{}, generation{};
    std::atomic<std::uint64_t> range{}, page{}, bytes{};
    std::atomic<std::uint64_t> claimed{}, engine_id{}, producer_done{}, detached{};
    std::atomic<std::uint64_t> failure{}, modeled_ns{}, completed_ns{};
};
struct alignas(64) ProgramObligationHeader {
    std::uint64_t magic{}, version{}, capacity{}, session{}, mapping_bytes{};
    std::atomic<std::uint64_t> next_sequence{1}, peer_version{}, peer_session{};
    std::atomic<std::uint64_t> peer_ready{}, fault{}, admission_closed{};
    std::atomic<std::uint64_t> active_demands{};
};

class CapacityProgramObligationTable {
public:
    static constexpr std::uint64_t magic = 0x484246504f424c31ULL;
    static constexpr std::uint64_t version = 1;
    static std::size_t region_bytes(std::uint32_t capacity) noexcept {
        const auto stride = sizeof(ProgramOriginAttachment) + sizeof(ProgramObligationRecord);
        if (!capacity || capacity > (std::numeric_limits<std::size_t>::max() -
                sizeof(ProgramObligationHeader)) / stride) return 0;
        return sizeof(ProgramObligationHeader) + capacity * stride;
    }
    CapacityProgramObligationTable() = default;
    CapacityProgramObligationTable(void* memory, std::size_t bytes) noexcept
        : memory_(memory), bytes_(bytes) {}
    bool initialize(std::uint32_t capacity, std::uint64_t session) noexcept {
        if (!memory_ || !session || region_bytes(capacity) != bytes_) return false;
        auto* h = ::new(memory_) ProgramObligationHeader{};
        h->magic = magic; h->version = version; h->capacity = capacity;
        h->session = session; h->mapping_bytes = bytes_;
        for (std::uint32_t i=0; i<capacity; ++i) {
            ::new(origin(i)) ProgramOriginAttachment{};
            ::new(record(i)) ProgramObligationRecord{};
        }
        return true;
    }
    bool valid() const noexcept {
        return memory_ && bytes_ >= sizeof(ProgramObligationHeader) &&
            header()->magic == magic && header()->version == version &&
            header()->capacity <= std::numeric_limits<std::uint32_t>::max() &&
            header()->session && header()->mapping_bytes == bytes_ &&
            region_bytes(static_cast<std::uint32_t>(header()->capacity)) == bytes_;
    }
    ProgramObligationHeader* header() const noexcept {
        return static_cast<ProgramObligationHeader*>(memory_);
    }
    std::uint32_t capacity() const noexcept {
        return static_cast<std::uint32_t>(header()->capacity);
    }
    ProgramOriginAttachment* origin(std::uint32_t slot) const noexcept {
        return reinterpret_cast<ProgramOriginAttachment*>(header()+1) + slot;
    }
    ProgramObligationRecord* record(std::uint32_t slot) const noexcept {
        auto* begin = reinterpret_cast<ProgramOriginAttachment*>(header()+1);
        return reinterpret_cast<ProgramObligationRecord*>(begin + capacity()) + slot;
    }
    bool publish_origin(const HbfRequest& request) noexcept {
        if (!valid() || !request.request_id || !request.page_generation ||
            request.sequence == std::numeric_limits<std::uint64_t>::max()) return false;
        auto* a=origin(request.sequence % capacity());
        a->publication.store(0, std::memory_order_release);
        a->session.store(header()->session); a->ticket.store(request.sequence);
        a->request.store(request.request_id); a->generation.store(request.page_generation);
        a->publication.store(request.sequence+1, std::memory_order_release);
        return true;
    }
    std::optional<ResolveOrigin> copy_origin(std::uint64_t ticket,
                                             std::uint64_t request) const noexcept {
        if (!valid() || ticket == std::numeric_limits<std::uint64_t>::max()) return {};
        auto* a=origin(ticket % capacity());
        if (a->publication.load(std::memory_order_acquire) != ticket+1) return {};
        ResolveOrigin result{a->session.load(),a->ticket.load(),a->request.load(),a->generation.load()};
        if (a->publication.load(std::memory_order_acquire) != ticket+1 ||
            result.session != header()->session || result.ticket != ticket ||
            result.request_id != request || !result.page_generation) return {};
        return result;
    }
    std::optional<ProgramObligationKey> key_at(std::uint32_t slot) const noexcept {
        if (!valid() || slot >= capacity()) return {};
        auto* r=record(slot);
        if (r->state.load(std::memory_order_acquire) == static_cast<std::uint64_t>(ProgramState::Free)) return {};
        const auto seq=r->sequence.load(std::memory_order_acquire);
        if (!seq) return {};
        return ProgramObligationKey{r->session.load(),seq,slot};
    }
    ProgramObligationRecord* get(ProgramObligationKey key) const noexcept {
        if (!valid() || key.slot >= capacity() || key.session != header()->session) return nullptr;
        auto* r=record(key.slot);
        return r->sequence.load(std::memory_order_acquire)==key.sequence &&
            r->session.load()==key.session && r->state.load()!=0 ? r : nullptr;
    }
    std::optional<ProgramObligationKey> reserve(const ResolveOrigin& source,
        std::uint32_t range, std::uint64_t page, std::uint32_t bytes) noexcept {
        if (!valid() || source.session != header()->session || !source.request_id ||
            !source.page_generation || !range || !bytes ||
            page > std::numeric_limits<std::uint64_t>::max()/bytes ||
            header()->fault.load()) return {};
        reclaim_acked();
        for (std::uint32_t i=0;i<capacity();++i) {
            auto* r=record(i); std::uint64_t expected=0;
            if (!r->state.compare_exchange_strong(expected,static_cast<std::uint64_t>(ProgramState::Reserved))) continue;
            auto next=header()->next_sequence.load();
            for (;;) {
                if (!next || next==std::numeric_limits<std::uint64_t>::max()) {
                    header()->fault.store(1); r->state.store(0); return {};
                }
                if (header()->next_sequence.compare_exchange_weak(next,next+1)) break;
            }
            r->session.store(source.session); r->ticket.store(source.ticket);
            r->request.store(source.request_id); r->generation.store(source.page_generation);
            r->range.store(range); r->page.store(page); r->bytes.store(bytes);
            r->claimed.store(0);r->engine_id.store(0);r->producer_done.store(0);
            r->detached.store(0);r->failure.store(0);r->modeled_ns.store(0);r->completed_ns.store(0);
            r->sequence.store(next,std::memory_order_release);
            return ProgramObligationKey{source.session,next,i};
        }
        return {};
    }
    bool commit(ProgramObligationKey key) noexcept {
        auto* r=get(key); if(!r)return false;
        auto expected=static_cast<std::uint64_t>(ProgramState::Reserved);
        return r->state.compare_exchange_strong(expected,static_cast<std::uint64_t>(ProgramState::Committed),std::memory_order_release);
    }
    bool cancel_reserved(ProgramObligationKey key) noexcept {
        auto* r=get(key); if(!r)return false;
        auto expected=static_cast<std::uint64_t>(ProgramState::Reserved);
        if(r->state.load()!=expected)return false;
        r->sequence.store(0,std::memory_order_release);
        return r->state.compare_exchange_strong(expected,0);
    }
    void producer_done(ProgramObligationKey key) noexcept {
        if(auto* r=get(key))r->producer_done.store(1,std::memory_order_release);
    }
    bool claim(ProgramObligationKey key) noexcept {
        auto* r=get(key); if(!r || r->state.load()!=static_cast<std::uint64_t>(ProgramState::Committed))return false;
        std::uint64_t expected=0;return r->claimed.compare_exchange_strong(expected,1);
    }
    bool mark_submitted(ProgramObligationKey key,std::uint64_t engine) noexcept {
        auto* r=get(key);if(!r||!engine||!r->claimed.load())return false;
        r->engine_id.store(engine);
        auto expected=static_cast<std::uint64_t>(ProgramState::Committed);
        return r->state.compare_exchange_strong(expected,static_cast<std::uint64_t>(ProgramState::Submitted),std::memory_order_release);
    }
    bool acknowledge_ready(ProgramObligationKey key,std::uint64_t engine,
        std::uint64_t modeled,std::uint64_t completed) noexcept {
        auto* r=get(key);if(!r||r->engine_id.load()!=engine)return false;
        if(r->state.load()==static_cast<std::uint64_t>(ProgramState::Acked))return true;
        r->modeled_ns.store(modeled);r->completed_ns.store(completed);
        auto expected=static_cast<std::uint64_t>(ProgramState::Submitted);
        return r->state.compare_exchange_strong(expected,static_cast<std::uint64_t>(ProgramState::Acked),std::memory_order_release);
    }
    void detach_dispatcher(ProgramObligationKey key) noexcept {
        if(auto* r=get(key))r->detached.store(1,std::memory_order_release);
    }
    void mark_unknown(ProgramObligationKey key,ProgramFailure reason) noexcept {
        if(auto* r=get(key)) {
            r->failure.store(static_cast<std::uint64_t>(reason));
            r->state.store(static_cast<std::uint64_t>(ProgramState::UnknownFailed),std::memory_order_release);
            header()->fault.store(1,std::memory_order_release);
        }
    }
    bool reclaim(ProgramObligationKey key) noexcept {
        auto* r=get(key);if(!r||!r->producer_done.load(std::memory_order_acquire)||
            !r->detached.load(std::memory_order_acquire))return false;
        auto expected=static_cast<std::uint64_t>(ProgramState::Acked);
        if(r->state.load()!=expected)return false;
        r->sequence.store(0,std::memory_order_release);
        return r->state.compare_exchange_strong(expected,0);
    }
    void reclaim_acked() noexcept {
        if(!valid())return;
        for(std::uint32_t i=0;i<capacity();++i)if(auto k=key_at(i))reclaim(*k);
    }
    std::optional<ProgramObligationKey> find(const ResolveOrigin& source) const noexcept {
        for(std::uint32_t i=0;i<capacity();++i) {
            auto k=key_at(i);if(!k)continue;auto* r=get(*k);
            if(r && r->ticket.load()==source.ticket && r->request.load()==source.request_id &&
                r->generation.load()==source.page_generation && r->session.load()==source.session)return k;
        }
        return {};
    }
    bool unresolved(std::optional<std::uint32_t> range={}) const noexcept {
        if(!valid())return false;
        for(std::uint32_t i=0;i<capacity();++i) {
            auto k=key_at(i);if(!k)continue;auto* r=get(*k);
            if(r && (!range||r->range.load()==*range))return true;
        }
        return false;
    }
private:
    void* memory_{};std::size_t bytes_{};
};
} // namespace hbfsim::host_service
