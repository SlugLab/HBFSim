// Flash effects of the FAST claims: the header's arithmetic, and the PTX the
// pass emits (nothing without the option; no call and no branch in the claim).
#include "transform.hpp"

#include <hbfsim/fast_settle.hpp>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <string>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); return 1; } } while (0)
namespace ff = hbfsim::fast_flash;

const char* kModule = R"(.version 9.0
.target sm_120
.address_size 64

.visible .entry reader(
	.param .u64 reader_param_0,
	.param .u64 reader_param_1
)
{
	.reg .b32 	%r<10>;
	.reg .b64 	%rd<10>;
	.shared .align 16 .b8 smem[64];

	ld.param.u64 	%rd1, [reader_param_0];
	ld.param.u64 	%rd2, [reader_param_1];
	mov.u32 	%r2, smem;
	mov.u32 	%r3, 16;
	cp.async.cg.shared.global [ %r2 + 0 ], [ %rd1 + 0 ], 0x10, %r3;
	cp.async.commit_group;
	cp.async.wait_group 	0;
	ld.shared.u32 	%r5, [%r2];
	ld.global.u32 	%r6, [%rd1+8192];
	add.s32 	%r7, %r6, %r5;
	st.global.u32 	[%rd2], %r7;
	ret;
}
)";

int main()
{
    auto s = std::make_unique<ff::State>();
    // Off, and the refusals.
    ff::fill(*s, {}, 0, 0);
    CHECK(s->word == 0);
    CHECK(!ff::valid({.banks = 3}));
    CHECK(!ff::valid({.banks = 2 * ff::kMaxBanks}));
    CHECK(!ff::valid({.banks = 8, .busy_period_log2 = 10, .busy_ns = 1024}));
    // Bank queue: two pages of one bank serialize, another bank does not.
    ff::fill(*s, {.banks = 8, .stripe_shift = 1}, 0, 0);
    CHECK(ff::bank_of(*s, 0) == 0 && ff::bank_of(*s, 1) == 0 && ff::bank_of(*s, 2) == 1 &&
          ff::bank_of(*s, 16) == 0);
    CHECK(ff::claim(*s, 0, 1000, 20000, 20000) == 21000);
    CHECK(ff::claim(*s, 1, 1500, 20000, 20000) == 41000);
    CHECK(ff::claim(*s, 2, 1500, 20000, 20000) == 21500);
    CHECK(ff::claim(*s, 0, 90000, 20000, 20000) == 110000);
    // The bus: two banks of one channel end together and leave one after the
    // other; the first bank is free when its page has left; another channel
    // is not affected; a read that ends later does not delay them.
    *s = {};
    ff::fill(*s, {.banks = 8, .channels = 2}, 0, 0, 500'000);  // 1 us per page and channel
    CHECK(s->bus_transfer == 8000);
    CHECK(ff::claim(*s, 0, 1000, 20000, 20000) == 22000);
    CHECK(ff::claim(*s, 2, 1000, 20000, 20000) == 23000);
    CHECK(ff::claim(*s, 1, 1000, 20000, 20000) == 22000);
    CHECK(ff::claim(*s, 8, 1000, 20000, 20000) == 43000);   // bank 0 from 22000
    CHECK(ff::claim(*s, 4, 1500, 20000, 20000) == 24000);
    // A slow page (a retry) and a page behind another of its bank do not hold
    // up the bus for the reads that end before them.
    CHECK(ff::claim(*s, 6, 1500, 160000, 20000) == 162500);
    CHECK(ff::claim(*s, 3, 90000, 20000, 20000) == 111000);
    CHECK(!ff::valid({.banks = 8, .channels = 3}) && !ff::valid({.channels = 2}));
    // Reads issued 15 us before the claim: the queues see the same reads, the
    // claimer waits for what is left, and never less than nothing.
    *s = {};
    ff::fill(*s, {.banks = 8, .lead_ns = 15000}, 0, 0);
    CHECK(ff::claim(*s, 0, 1000, 20000, 20000) == 6000);
    CHECK(ff::claim(*s, 8, 1000, 20000, 20000) == 26000);
    ff::fill(*s, {.banks = 8, .lead_ns = 90000}, 0, 0);
    CHECK(ff::claim(*s, 1, 1000, 20000, 20000) == 1001);
    // Program windows, a cap, and units of four banks.
    ff::fill(*s, {.banks = 8, .unit_shift = 2, .busy_period_log2 = 20, .busy_ns = 5000,
                  .busy_stride_ns = 1 << 19}, 0, 0);
    CHECK(ff::busy_wait(*s, 0, 1000) == 4000 && ff::busy_wait(*s, 3, 1000) == 4000);
    CHECK(ff::busy_wait(*s, 4, 1000) == 0 && ff::busy_wait(*s, 4, (1 << 19) + 1) == 4999);
    CHECK(ff::busy_wait(*s, 0, 5000) == 0 && ff::busy_wait(*s, 0, 1 << 20) == 5000);
    s->busy_cap_ns = 1000;
    CHECK(ff::busy_wait(*s, 0, 1000) == 1000);

#if !defined(HBFSIM_TEST_DEVICE_HELPER_PTX)
    std::puts("fast_flash: no device helper in this build; emission not checked");
    return 0;
#endif
    hbfsim::ptx::TransformRequest request{};
    request.full_ptx = kModule;
    request.fast_settle = request.fast_consume = true;
    for (bool slack : {false, true}) {
        request.fast_consume_slack = slack;
        request.fast_flash = false;
        const auto without = hbfsim::ptx::transform_ptx(request);
        CHECK(without.output_ptx.find("hbfsim_fl_") == std::string::npos);
        request.fast_flash = true;
        const auto with = hbfsim::ptx::transform_ptx(request);
        std::size_t claims = 0;
        for (auto at = with.output_ptx.find("FAST flash claim"); at != std::string::npos;
             at = with.output_ptx.find("FAST flash claim", at + 1), ++claims) {
            const auto body = with.output_ptx.substr(at, with.output_ptx.find("1099511627776;", at) - at);
            CHECK(body.find("call") == std::string::npos);
            // The bus is walked in the order of its own atomics: the clock is
            // read again once the bank's atomic has returned. The branch that
            // forces this is never taken, and it is the only one.
            const auto bank = body.find("atom.relaxed.gpu.global.add.u64"), bus = body.rfind("red.relaxed");
            const auto clock = body.find("%globaltimer", bank);
            CHECK(clock != std::string::npos && clock < bus);
            CHECK(body.find(" bra ") == body.rfind(" bra "));
            CHECK(body.find("atom.relaxed.gpu.global.add.u64") != std::string::npos);
            CHECK(body.find("div.") == std::string::npos && body.find("rem.") == std::string::npos);
        }
        CHECK(claims == 2);
        // The ordinary load keeps its issue time for the fold and the trace;
        // the queues use the time at the atomics.
        CHECK(with.output_ptx.find(", %hbfsim_cw_tc;\n    mov.u64 %hbfsim_fl_t_") != std::string::npos);
#if defined(HBFSIM_TEST_PTXAS)
        std::ofstream("fast_flash_test.ptx") << with.output_ptx;
        CHECK(std::system(HBFSIM_TEST_PTXAS " -arch=sm_120 -o /dev/null fast_flash_test.ptx") == 0);
#endif
    }
    std::puts("ok");
    return 0;
}
