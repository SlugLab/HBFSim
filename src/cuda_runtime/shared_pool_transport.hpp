#pragma once

#include "shared_pool.hpp"
#include <chrono>
#include <cerrno>
#include <string>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <poll.h>
#include <sys/socket.h>
#include <sys/un.h>

namespace hbfsim::shared_pool {
namespace wire {
using Clock = std::chrono::steady_clock;

inline std::uint64_t now_ns()
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        Clock::now().time_since_epoch()).count();
}

// One request per private stream. Only this elapsed interval crosses hosts.
// The version word also rejects mismatched byte order.
constexpr std::uint64_t version = 0x4842464c494e4b01ULL;
struct Request {
    std::uint64_t tag;
    Link link;
    std::uint64_t pages, elapsed_ns;
};
struct Reply { std::uint64_t tag, duration_ns; };
static_assert(sizeof(Request) == 48 && sizeof(Reply) == 16);

struct Socket {
    int fd;
    ~Socket() { if (fd >= 0) close(fd); }
    Socket(const Socket&) = delete;
    explicit Socket(int fd) : fd(fd) {}
};

inline sockaddr_un address(const char* path)
{
    sockaddr_un addr{};
    if (!path || path[0] != '/' || std::strlen(path) >= sizeof(addr.sun_path))
        throw std::runtime_error("expected an absolute Unix pool socket path");
    addr.sun_family = AF_UNIX;
    std::strcpy(addr.sun_path, path);
    return addr;
}

// A bounded exchange, including partial reads and writes. Never retry a
// failed reservation: the broker may already have advanced the tail.
template<class T>
bool exchange(int fd, T& value, bool send_value, Clock::time_point deadline)
{
    auto* p = reinterpret_cast<char*>(&value);
    auto left = sizeof(value);
    while (left) {
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            deadline - Clock::now()).count();
        if (ms <= 0) return false;
        pollfd poll_fd{fd, static_cast<short>(send_value ? POLLOUT : POLLIN), 0};
        const int ready = poll(&poll_fd, 1, static_cast<int>(ms));
        if (ready < 0 && errno == EINTR) continue;
        if (ready <= 0) return false;
        const auto n = send_value ? send(fd, p, left, MSG_DONTWAIT | MSG_NOSIGNAL)
                                  : recv(fd, p, left, MSG_DONTWAIT);
        if (n < 0 && (errno == EINTR || errno == EAGAIN)) continue;
        if (n <= 0) return false;
        left -= n;
        p += n;
    }
    return true;
}
} // namespace wire

class Client {
    std::optional<Queue> local_;
    Link link_;
    sockaddr_un addr_{};
public:
    Client(const char* path, Link link) : link_(link)
    {
        const auto* mode = std::getenv("HBFSIM_SHARED_POOL_TRANSPORT");
        if (!mode || !*mode || !std::strcmp(mode, "file")) {
            local_.emplace(path, link);
            return;
        }
        if (std::strcmp(mode, "unix"))
            throw std::runtime_error("expected file or unix pool transport");
        addr_ = wire::address(path);
        struct stat st{};
        if (lstat(path, &st) || !S_ISSOCK(st.st_mode) ||
            st.st_uid != geteuid() || (st.st_mode & 077))
            throw std::runtime_error("missing or non-private shared pool socket");
    }

    // Whether another client may use the link. A broker does not say.
    bool shared() const noexcept { return !local_ || local_->clients() > 1; }

    std::uint64_t reserve_launch(std::uint64_t elapsed, std::uint64_t pages) noexcept
    {
        if (local_) {
            const auto now = wire::now_ns();
            return local_->reserve(now - std::min(now, elapsed), pages);
        }
        wire::Socket fd(socket(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0));
        if (fd.fd < 0 || connect(fd.fd, reinterpret_cast<sockaddr*>(&addr_), sizeof(addr_)))
            return 0;
        wire::Request req{wire::version, link_, pages, elapsed};
        wire::Reply reply{};
        const auto deadline = wire::Clock::now() + std::chrono::seconds(2);
        if (!wire::exchange(fd.fd, req, true, deadline) ||
            !wire::exchange(fd.fd, reply, false, deadline) || reply.tag != wire::version)
            return 0;
        return reply.duration_ns;
    }
};

// A broker owns one local file queue. An SSH stream-local forward can
// carry requests from another machine without a network listener.
class Broker {
    sockaddr_un addr_;
    wire::Socket listener_{socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0)};
    std::string state_;
    std::optional<Queue> queue_;
    Link link_{};
    bool trace_;
public:
    Broker(const char* path, const char* state, bool trace = false)
        : addr_(wire::address(path)), state_(state), trace_(trace)
    {
        const std::string name(path);
        const auto dir = name.substr(0, name.rfind('/'));
        struct stat st{};
        if (stat(dir.c_str(), &st) || !S_ISDIR(st.st_mode) ||
            st.st_uid != geteuid() || (st.st_mode & 077) || state_[0] != '/')
            throw std::runtime_error("expected a private pool directory and absolute state path");
        if (bind(listener_.fd, reinterpret_cast<sockaddr*>(&addr_), sizeof(addr_)))
            throw std::runtime_error("cannot bind private pool socket");
        if (chmod(path, 0600) || listen(listener_.fd, 32)) {
            unlink(path);
            throw std::runtime_error("cannot listen on private pool socket");
        }
    }
    ~Broker() { unlink(addr_.sun_path); }

    void serve_one()
    {
        wire::Socket fd(accept4(listener_.fd, nullptr, nullptr, SOCK_CLOEXEC));
        if (fd.fd < 0) throw std::runtime_error("pool accept failed");
        const auto deadline = wire::Clock::now() + std::chrono::seconds(2);
        wire::Request req{};
        if (!wire::exchange(fd.fd, req, false, deadline) ||
            req.tag != wire::version || !req.pages) return;
        wire::Reply reply{wire::version, 0};
        try {
            if (!queue_) {
                queue_.emplace(state_.c_str(), req.link);
                link_ = req.link;
            } else if (req.link != link_) {
                throw std::runtime_error("link parameters differ");
            }
            const auto now = wire::now_ns();
            const auto arrival = now - std::min(now, req.elapsed_ns);
            reply.duration_ns = queue_->reserve(arrival, req.pages);
            if (trace_) {
                std::fprintf(stderr, "arrival_ns=%llu pages=%llu elapsed_ns=%llu duration_ns=%llu\n",
                             (unsigned long long)arrival, (unsigned long long)req.pages,
                             (unsigned long long)req.elapsed_ns, (unsigned long long)reply.duration_ns);
            }
        } catch (const std::runtime_error& e) {
            std::fprintf(stderr, "HBFSim pool: %s\n", e.what());
        }
        (void)wire::exchange(fd.fd, reply, true, deadline);
    }
};
} // namespace hbfsim::shared_pool
