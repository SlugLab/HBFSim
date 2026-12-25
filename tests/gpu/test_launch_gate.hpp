// The launch gate of a live test that opens one context after another in one process, without an agent.
// Include it in the test's only source file: libhbfsim looks hbfsim_launch_gate_get_api up in the process.
#pragma once

#include <hbfsim/launch_gate_abi.hpp>

#include <cuda.h>

#include <cstdint>

namespace test_gate {
// Every context gets a number of its own. A rewritten module remembers its context's state under (control address,
// generation). If a module outlives its context and the next context has the same address and the same number, the
// module takes the old state for its own and reads memory that is already freed.
inline std::uint64_t generation{20};
inline std::uintptr_t alias{}, current{};

inline int activate(std::uintptr_t owner, std::uintptr_t device, std::uintptr_t, int, std::uint64_t* out) noexcept
{
    if (current || !device || !owner) return -1;
    alias = device;
    current = owner;
    *out = ++generation;
    return 0;
}
inline int publish(std::uintptr_t owner, std::uint64_t number, std::uintptr_t begin, std::uintptr_t end,
                   hbfsim::LaunchGatePublishRange callback, void* argument) noexcept
{
    return current == owner && number == generation && callback && end > begin ? callback(argument) : -1;
}
inline int retire(std::uintptr_t owner, std::uint64_t number, std::uintptr_t* token) noexcept
{
    if (current != owner || number != generation || cuCtxSynchronize() != CUDA_SUCCESS) return -1;
    *token = owner;
    return 0;
}
inline int invalidate(std::uintptr_t token) noexcept { return token == current ? (alias = 0, 0) : -1; }
inline int finish(std::uintptr_t token) noexcept { return token == current ? (current = 0, 0) : -1; }
inline int quarantine(std::uintptr_t) noexcept { return -1; }
inline const hbfsim::LaunchGateApiV2 api{2, sizeof(hbfsim::LaunchGateApiV2), activate, publish, publish,
                                         retire, invalidate, finish, quarantine};
}  // namespace test_gate

extern "C" const void* hbfsim_launch_gate_get_api(std::uint32_t version) noexcept
{
    return version == 2 ? &test_gate::api : nullptr;
}
