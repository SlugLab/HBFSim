#pragma once

// Pieces of the host entry hbfsim_prefetch_async (include/hbfsim/prefetch.h)
// that do not need the launch gate's internals: argument checks, the range
// test against the gate's registered spans, the embedded kernel module, and
// the per-CUDA-context cache of the loaded module.

#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <optional>
#include <string_view>
#include <vector>

namespace hbfsim::prefetch {

inline constexpr const char* kKernelName = "__hbfsim_prefetch_kernel_v1";

// PTX of the prefetch kernel module (src/cuda_runtime/device/prefetch_kernel.cu);
// empty when the build had no CUDA device compiler.
std::string_view kernel_ptx() noexcept;

// address != 0, bytes != 0 and address + bytes does not wrap.
bool valid_span(std::uintptr_t address, std::size_t bytes) noexcept;

// [address, address + bytes) lies inside one span (fields base, bytes).
template <class Span>
bool inside_one(const std::vector<Span>& spans, std::uintptr_t address,
                std::size_t bytes) noexcept
{
    for (const auto& span : spans) {
        if (address >= span.base && bytes <= span.bytes &&
            address - span.base <= span.bytes - bytes) {
            return true;
        }
    }
    return false;
}

struct LoadedModule {
    std::uintptr_t module{0};
    std::uintptr_t function{0};
    std::uintptr_t clock{0};
    std::uintptr_t routed{0};
    // Kernels that number the launches of CUDA graphs (graph_replay.hpp).
    std::uintptr_t graph_number{0};
    std::uintptr_t launch_id{0};
};

// One loaded prefetch module per CUDA context. An entry is dropped when the
// timing-binding registry forgets its module (context destroyed, primary
// context reset), because the driver destroyed the module with the context.
class ModuleCache {
  public:
    std::optional<LoadedModule> find(std::uintptr_t cuda_context) const;
    void insert(std::uintptr_t cuda_context, LoadedModule loaded);
    void erase_module(std::uintptr_t module) noexcept;

  private:
    mutable std::mutex mutex_;
    std::map<std::uintptr_t, LoadedModule> modules_;
};

}  // namespace hbfsim::prefetch
