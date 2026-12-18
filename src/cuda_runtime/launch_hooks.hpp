#pragma once

// Launch hooks: callables the launch gate runs once per top-level launch,
// after the pass-manifest refresh and before the launch's coverage record is
// written. Only launches the gate is about to allow run hooks. A hook that
// returns non-zero (or throws) turns the launch into a denial with reason
// "launch_hook_failed" and the hook's name as the operation; hooks after it
// are not run. Hooks must not register or unregister hooks (refused with -2),
// and run while the gate holds its launch lock, so they must not register,
// unregister or retire HBF ranges or timing owners either. Hooks run on the
// launching thread and add to the launch latency.
//
// Other components register through the C functions, which the launch gate
// library exports; code inside the gate may use the C++ registry directly.

#include <atomic>
#include <cstdint>
#include <shared_mutex>
#include <string>
#include <vector>

extern "C" {

struct hbfsim_launch_hook_info_v1 {
    std::uint32_t struct_bytes;  // sizeof(hbfsim_launch_hook_info_v1)
    std::uint32_t has_geometry;  // grid and block are valid
    const char* module_id;       // empty when the module is unknown
    const char* kernel;
    std::uint32_t grid[3];
    std::uint32_t block[3];
    std::uint8_t modeled;
    std::uint8_t requires_instrumented_execution;
    std::uint8_t reserved[6];
};

typedef int (*hbfsim_launch_hook_v1)(const hbfsim_launch_hook_info_v1* info,
                                     void* state);

// Returns 0 and stores a non-zero id in *id (when id is not null); -1 for a
// null hook or name; -2 when called from inside a hook.
int hbfsim_launch_hook_register_v1(const char* name, hbfsim_launch_hook_v1 hook,
                                   void* state, std::uint64_t* id) noexcept;
// Returns 0 once no call of the hook is in flight; -1 for an unknown id; -2
// when called from inside a hook.
int hbfsim_launch_hook_unregister_v1(std::uint64_t id) noexcept;
}

namespace hbfsim::launch_hooks {

class Registry {
  public:
    int add(const char* name, hbfsim_launch_hook_v1 hook, void* state,
            std::uint64_t* id) noexcept;
    int remove(std::uint64_t id) noexcept;
    // Runs the hooks in registration order. Returns false at the first
    // failing hook and stores its name in *failed (when not null).
    bool run(const hbfsim_launch_hook_info_v1& info,
             std::string* failed) noexcept;
    bool empty() const noexcept;

  private:
    struct Entry {
        std::uint64_t id;
        std::string name;
        hbfsim_launch_hook_v1 hook;
        void* state;
    };
    mutable std::shared_mutex mutex_;
    std::vector<Entry> entries_;
    std::atomic<std::size_t> count_{0};
    std::uint64_t next_id_{1};
};

Registry& process_registry() noexcept;

}  // namespace hbfsim::launch_hooks
