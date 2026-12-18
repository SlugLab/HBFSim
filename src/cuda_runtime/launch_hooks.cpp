#include "launch_hooks.hpp"

#include <algorithm>
#include <mutex>

namespace hbfsim::launch_hooks {
namespace {

// Set while this thread runs hooks: registry changes from inside a hook would
// deadlock on the registry lock, so they are refused.
thread_local bool running_hooks = false;

struct RunningScope {
    RunningScope() { running_hooks = true; }
    ~RunningScope() { running_hooks = false; }
};

}  // namespace

int Registry::add(const char* name, hbfsim_launch_hook_v1 hook, void* state,
                  std::uint64_t* id) noexcept
{
    if (running_hooks) return -2;
    if (name == nullptr || hook == nullptr) return -1;
    try {
        std::unique_lock lock(mutex_);
        const auto assigned = next_id_++;
        entries_.push_back({assigned, name, hook, state});
        count_.store(entries_.size(), std::memory_order_release);
        if (id != nullptr) *id = assigned;
        return 0;
    } catch (...) {
        return -1;
    }
}

int Registry::remove(std::uint64_t id) noexcept
{
    if (running_hooks) return -2;
    // The exclusive lock waits for every run() in flight.
    std::unique_lock lock(mutex_);
    const auto found =
        std::find_if(entries_.begin(), entries_.end(),
                     [id](const Entry& entry) { return entry.id == id; });
    if (found == entries_.end()) return -1;
    entries_.erase(found);
    count_.store(entries_.size(), std::memory_order_release);
    return 0;
}

bool Registry::run(const hbfsim_launch_hook_info_v1& info,
                   std::string* failed) noexcept
{
    if (empty()) return true;
    std::shared_lock lock(mutex_);
    RunningScope scope;
    for (const auto& entry : entries_) {
        int result = -1;
        try {
            result = entry.hook(&info, entry.state);
        } catch (...) {
            result = -1;
        }
        if (result != 0) {
            if (failed != nullptr) {
                try {
                    *failed = entry.name;
                } catch (...) {
                }
            }
            return false;
        }
    }
    return true;
}

bool Registry::empty() const noexcept
{
    return count_.load(std::memory_order_acquire) == 0;
}

Registry& process_registry() noexcept
{
    static Registry registry;
    return registry;
}

}  // namespace hbfsim::launch_hooks

extern "C" int hbfsim_launch_hook_register_v1(const char* name,
    hbfsim_launch_hook_v1 hook, void* state, std::uint64_t* id) noexcept
{
    return hbfsim::launch_hooks::process_registry().add(name, hook, state, id);
}

extern "C" int hbfsim_launch_hook_unregister_v1(std::uint64_t id) noexcept
{
    return hbfsim::launch_hooks::process_registry().remove(id);
}
