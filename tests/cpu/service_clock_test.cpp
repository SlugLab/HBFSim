// The clocks of the Comprehensive service (HBFSIM_COMPREHENSIVE_CLOCK=scaled and live).
#include "../../src/host_service/service_clock.hpp"

#include <cstdio>
#define CHECK(x) do { if (!(x)) { std::printf("line %d: %s\n", __LINE__, #x); return 1; } } while (0)

int main()
{
    hbfsim::host_service::ServiceClock clock(1000, 50);
    CHECK(clock.horizon(5'000'000) == 0);  // nothing seen yet
    // GPU clock 7,000,000 ahead of the host; the first request took 300 to arrive, the second 100.
    clock.observe(8'000'000, 1'000'300);
    CHECK(clock.horizon(1'000'300) == (8'000'000 - 50) / 1000);
    clock.observe(8'500'000, 1'500'100);
    CHECK(clock.horizon(1'500'100) == (8'500'000 - 50) / 1000);
    clock.observe(8'600'000, 1'700'000);  // a slow one does not move the estimate back
    CHECK(clock.horizon(1'700'000) == (8'699'900 - 50) / 1000);
    CHECK(clock.max_delivery_ns() == 99'900);
    // Arrivals enter MQSim in device time; one that comes after MQSim passed it is late.
    CHECK(clock.schedule(8'600'000, 8'000) == 8'600);
    CHECK(clock.late() == 0);
    CHECK(clock.schedule(8'600'000, 8'640) == 8'640);
    CHECK(clock.late() == 1 && clock.max_late_ns() == 40);

    // The clock of a device at its own speed (HBFSIM_COMPREHENSIVE_CLOCK=live): MQSim may run 'ahead' past the GPU.
    hbfsim::host_service::LiveClock live(20'000);
    CHECK(live.horizon(5'000'000) == 0);
    live.observe(8'000'000, 1'000'300);
    CHECK(live.horizon(1'000'300) == 8'020'000);
    live.observe(8'500'000, 1'500'100);  // came faster: a closer estimate
    CHECK(live.horizon(1'500'100) == 8'520'000);
    live.observe(8'600'000, 1'700'000);  // a slow delivery does not move it
    CHECK(live.horizon(1'700'000) == 8'719'900);
    // The GPU clock falls back by 500 per 30 ms. After two windows the old, too large lead is forgotten.
    for (std::uint64_t i = 1; i <= 3; ++i) live.observe(8'500'000 + i * 30'000'000 - i * 500, 1'500'100 + i * 30'000'000);
    CHECK(live.horizon(91'500'100) <= 98'500'000 - 500 + 20'000);
    CHECK(live.horizon(91'500'100) >= 98'498'500 + 20'000);
    return 0;
}
