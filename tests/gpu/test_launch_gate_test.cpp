// Two contexts in a row at the same control address get different generations from the gate of the live tests.
// No GPU is used.
#include "test_launch_gate.hpp"

#include <cstdio>

int main()
{
    const auto* api = static_cast<const hbfsim::LaunchGateApiV2*>(hbfsim_launch_gate_get_api(2));
    const auto [version, bytes, activate, publish, unpublish, retire, invalidate, finish, quarantine] = *api;
    constexpr std::uintptr_t owner = 1, control = 4096;
    std::uint64_t first = 0, second = 0, third = 0;
    const auto call = [](void*) noexcept { return 0; };
    bool ok = activate(owner, control, 0, 0, &first) == 0 && activate(owner, control, 0, 0, &third) != 0;
    ok = ok && publish(owner, first, 0, 1, call, nullptr) == 0;
    ok = ok && invalidate(owner) == 0 && finish(owner) == 0;
    ok = ok && activate(owner, control, 0, 0, &second) == 0;
    ok = ok && publish(owner, second, 0, 1, call, nullptr) == 0;
    ok = ok && publish(owner, first, 0, 1, call, nullptr) != 0;  // a range of the first context
    std::printf("generations %llu and %llu\n", static_cast<unsigned long long>(first), static_cast<unsigned long long>(second));
    return ok && first != second ? 0 : 1;
}
