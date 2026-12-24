#pragma once

#include <hbfsim/fast_settle.hpp>
#include <atomic>
#include <fcntl.h>
#include <stdexcept>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace hbfsim::shared_pool {

struct Link {
    std::uint64_t page_bytes, transfer_ps, rtt_ns;
    bool operator==(const Link&) const = default;
};

// One owner-private file per job. Only initialization takes the file lock.
// A process that exits leaves its reservations intact and no lock behind.
class Queue {
    static constexpr std::uint64_t magic = 0x484246504f4f4c02ULL; // HBFPOOL v2
    struct State {
        std::uint64_t version;
        Link link;
        std::uint64_t tail_ns;
        std::uint64_t clients;  // attached now; one that crashed stays counted
    };
    State* state_;
    static_assert(std::atomic_ref<std::uint64_t>::is_always_lock_free);

public:
    Queue(const char* path, Link link)
    {
        if (!path || path[0] != '/' || !link.page_bytes || !link.transfer_ps)
            throw std::runtime_error("expected absolute shared pool path and nonzero link");
        struct File {
            int fd;
            ~File() { if (fd >= 0) close(fd); }
        } file{open(path, O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK, 0600)};
        struct stat st{};
        if (file.fd < 0 || flock(file.fd, LOCK_EX) || fstat(file.fd, &st) ||
            !S_ISREG(st.st_mode) || st.st_uid != geteuid() || (st.st_mode & 077) || st.st_nlink != 1)
            throw std::runtime_error("cannot open a private regular shared pool file");
        const bool fresh = st.st_size == 0;
        if (fresh ? ftruncate(file.fd, sizeof(State)) != 0 : st.st_size != sizeof(State))
            throw std::runtime_error("invalid shared pool file size");
        void* p = mmap(nullptr, sizeof(State), PROT_READ | PROT_WRITE, MAP_SHARED, file.fd, 0);
        if (p == MAP_FAILED) throw std::runtime_error("cannot map shared pool");
        state_ = static_cast<State*>(p);
        if (fresh) {
            *state_ = State{magic, link, 0, 0};
        } else if (state_->version != magic || state_->link != link) {
            munmap(p, sizeof(State));
            throw std::runtime_error("shared pool version or link parameters differ");
        }
        // mmap retains the open file description even after close().
        if (flock(file.fd, LOCK_UN)) {
            munmap(p, sizeof(State));
            throw std::runtime_error("cannot unlock shared pool");
        }
        std::atomic_ref(state_->clients).fetch_add(1);
    }
    ~Queue()
    {
        std::atomic_ref(state_->clients).fetch_sub(1);
        munmap(state_, sizeof(State));
    }
    Queue(const Queue&) = delete;
    Queue& operator=(const Queue&) = delete;

    std::uint64_t clients() const noexcept
    {
        return std::atomic_ref(state_->clients).load(std::memory_order_relaxed);
    }

    // Return time from arrival through the end of the transfer, excluding
    // RTT. All clients supply timestamps from the same host monotonic clock.
    std::uint64_t reserve(std::uint64_t arrival_ns, std::uint64_t pages) noexcept
    {
        const auto transfer = fast_settle::ps_to_ns(
            fast_settle::sat_mul64(pages, state_->link.transfer_ps));
        std::atomic_ref tail(state_->tail_ns);
        auto old = tail.load(std::memory_order_relaxed);
        for (;;) {
            const auto end = arch::sat_add(std::max(arrival_ns, old), transfer);
            if (tail.compare_exchange_weak(old, end, std::memory_order_relaxed))
                return end - arrival_ns;
        }
    }
};
} // namespace hbfsim::shared_pool
