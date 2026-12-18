#include "prefetch_entry.hpp"

#if defined(HBFSIM_HAVE_PREFETCH_PTX) && HBFSIM_HAVE_PREFETCH_PTX
#include "hbf_prefetch_ptx.hpp"
#endif

namespace hbfsim::prefetch {

std::string_view kernel_ptx() noexcept
{
#if defined(HBFSIM_HAVE_PREFETCH_PTX) && HBFSIM_HAVE_PREFETCH_PTX
    return kPrefetchKernelPtx;
#else
    return {};
#endif
}

bool valid_span(std::uintptr_t address, std::size_t bytes) noexcept
{
    return address != 0 && bytes != 0 && bytes <= UINTPTR_MAX - address;
}

std::optional<LoadedModule> ModuleCache::find(std::uintptr_t cuda_context) const
{
    std::lock_guard lock(mutex_);
    const auto found = modules_.find(cuda_context);
    if (found == modules_.end()) return std::nullopt;
    return found->second;
}

void ModuleCache::insert(std::uintptr_t cuda_context, LoadedModule loaded)
{
    std::lock_guard lock(mutex_);
    modules_.insert_or_assign(cuda_context, loaded);
}

void ModuleCache::erase_module(std::uintptr_t module) noexcept
{
    std::lock_guard lock(mutex_);
    for (auto item = modules_.begin(); item != modules_.end();) {
        if (item->second.module == module) {
            item = modules_.erase(item);
        } else {
            ++item;
        }
    }
}

}  // namespace hbfsim::prefetch
