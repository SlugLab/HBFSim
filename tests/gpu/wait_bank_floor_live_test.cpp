// Read the page deadlines and queue totals of a real transformed commit group.
// No host elapsed-time threshold is used. A primed queue makes the expected
// completion independent of the instant at which the GPU starts the warp.
#include "settle_live_fixture.hpp"
#include <algorithm>
#include <filesystem>
#include <iostream>

namespace
{
using namespace settle_live;
using U = std::uint64_t;

// Queue units are 1/8 ns, deadlines are 8 ns ticks, and sensing takes 20 us.
constexpr U deadline(U start_ns, unsigned slots, unsigned turn)
{
    return ((start_ns >> 3) + ((U(slots) * turn + 32) >> 6) + 2500) & 0x7fffffffULL;
}
constexpr std::int64_t difference(U actual, U expected)
{
    return (std::int64_t((actual - expected + 0x40000000ULL) & 0x7fffffffULL) - 0x40000000LL) * 8;
}
constexpr bool valid(U delta, unsigned slots, unsigned turn, U actual, U expected)
{
    const auto error = difference(actual, expected);
    return delta == U(slots) * turn && error >= -8 && error <= 8;
}

static_assert(difference(1u, 0x7fffffffU) == 16);
static_assert(difference(0x7fffffffU, 1u) == -16);
static_assert(valid(1366, 2, 683, deadline(0, 2, 683), deadline(0, 2, 683)));
static_assert(!valid(683, 2, 683, deadline(0, 2, 683), deadline(0, 2, 683)));
static_assert(!valid(2049, 2, 683, deadline(0, 2, 683), deadline(0, 2, 683)));
static_assert(!valid(1366, 2, 683, deadline(0, 1, 683), deadline(0, 2, 683)));

// Take the PTX version and target from the kernels built by this toolchain.
std::string header()
{
    auto source = read_file(HBFSIM_SETTLE_LIVE_PTX);
    auto first = source.find(".version ");
    auto last = source.find(".address_size 64", first);
    if (first == std::string::npos || last == std::string::npos)
        throw std::runtime_error("missing PTX header");
    return source.substr(first, last - first) + ".address_size 64\n";
}
constexpr const char *stamp_ptx = R"(
.visible .entry stamp(.param .u64 arg) {
    .reg .u64 addr, t;
    ld.param.u64 addr,[arg];
    mov.u64 t,%globaltimer;
    st.global.u64 [addr],t;
    ret;
}
)";
constexpr const char *copy_ptx = R"(

.visible .entry copy_pair(
    .param .u64 base,
    .param .u64 output
)
.reqntid 32
{
    .reg .b32 %r<12>;
    .reg .b64 %rd<8>;
    .shared .align 16 .b8 smem[1024];
    ld.param.u64 %rd1, [base];
    ld.param.u64 %rd2, [output];
    mov.u32 %r1, %tid.x;
    mul.wide.u32 %rd3, %r1, 16;
    add.s64 %rd1, %rd1, %rd3;
    add.s64 %rd4, %rd1, 4096;
    mov.u32 %r2, smem;
    shl.b32 %r3, %r1, 4;
    add.u32 %r2, %r2, %r3;
    mov.u32 %r7, 16;
    add.u32 %r8, %r2, 512;
    cp.async.cg.shared.global [ %r2 + 0 ], [ %rd1 + 0 ], 0x10, %r7;
    cp.async.cg.shared.global [ %r8 + 0 ], [ %rd4 + 0 ], 0x10, %r7;
    cp.async.commit_group;
    cp.async.wait_group 0;
    bar.sync 0;
    ld.shared.u32 %r4, [%r2];
    ld.shared.u32 %r5, [%r2+512];
    xor.b32 %r4, %r4, %r5;
    mul.wide.u32 %rd5, %r1, 4;
    add.s64 %rd2, %rd2, %rd5;
    st.global.u32 [%rd2], %r4;
    ret;
}
)";

// Block b reads page b in eight steps of 512 bytes, the rows of 16 lanes each time, and starts a step when the data of
// the last one is there. output[2b], [2b + 1]: when it began and ended.
constexpr const char *steps_ptx = R"(

.visible .entry copy_steps(
    .param .u64 base,
    .param .u64 output
)
.reqntid 32
{
    .reg .pred %p<3>;
    .reg .b32 %r<16>;
    .reg .b64 %rd<12>;
    .shared .align 16 .b8 smem2[512];
    ld.param.u64 %rd1, [base];
    ld.param.u64 %rd2, [output];
    mov.u64 %rd9, %globaltimer;
    mov.u32 %r1, %tid.x;
    mov.u32 %r2, %ctaid.x;
    mul.wide.u32 %rd3, %r2, 4096;
    add.s64 %rd1, %rd1, %rd3;
    mul.wide.u32 %rd4, %r1, 16;
    add.s64 %rd1, %rd1, %rd4;
    mov.u32 %r3, smem2;
    shl.b32 %r4, %r1, 4;
    add.u32 %r3, %r3, %r4;
    mov.u32 %r5, 0;
    mov.u32 %r7, 0;
    mov.u32 %r8, 16;
$L__steps:
    cp.async.cg.shared.global [ %r3 + 0 ], [ %rd1 + 0 ], 0x10, %r8;
    cp.async.commit_group;
    cp.async.wait_group 0;
    bar.sync 0;
    ld.shared.u32 %r6, [%r3];
    xor.b32 %r7, %r7, %r6;
    add.s64 %rd1, %rd1, 512;
    add.u32 %r5, %r5, 1;
    setp.lt.u32 %p1, %r5, 8;
    @%p1 bra $L__steps;
    mul.wide.u32 %rd5, %r2, 8;
    add.s64 %rd2, %rd2, %rd5;
    setp.eq.u32 %p2, %r7, 1;
    @%p2 st.global.u32 [%rd2], %r7;
    bar.sync 0;
    mov.u64 %rd10, %globaltimer;
    cvt.u32.u64 %r9, %rd9;
    cvt.u32.u64 %r10, %rd10;
    setp.eq.u32 %p2, %r1, 0;
    @%p2 st.global.u32 [%rd2], %r9;
    @%p2 st.global.u32 [%rd2+4], %r10;
    ret;
}
)";

static void require(bool ok, const std::string &what)
{
    if (!ok)
        throw std::runtime_error(what);
}
static auto request(bool striped)
{
    return Fixture::wait_request(header() + copy_ptx, {.stacks = striped, .banks = true});
}
void emit(const std::filesystem::path &dir)
{
    const auto save = [&](const std::string &name, const std::string &code) {
        std::ofstream file(dir / name);
        require(bool(file << code << std::flush), "cannot write " + name);
    };
    save("stamp.ptx", header() + stamp_ptx);
    save("copy_pair.ptx", header() + copy_ptx);
    for (int i = 0; i < 2; i++) {
        const auto r = hbfsim::ptx::transform_ptx(request(i));
        require(r.modified && r.wait_mode == "wait", "unexpected mode " + r.wait_mode + " " + r.consume_refusal);
        save("pair" + std::to_string(i) + ".ptx", r.output_ptx);
    }
}
using Matrix = std::array<std::array<U, 16>, fs::kWaitChannels>;
static_assert(sizeof(Matrix) == sizeof(fs::Area::all_queue));
static U now(CUfunction stamp, CUdeviceptr out)
{
    void *args[] = {&out};
    ck(cuLaunchKernel(stamp, 1, 1, 1, 1, 1, 1, 0, nullptr, args, nullptr), "timer");
    U t;
    ck(cuMemcpyDtoH(&t, out, sizeof(t)), "timestamp");
    return t;
}
struct Case {
    const char *name;
    unsigned stride;
    bool hbm, busy, covered;
};
void run_case(const Case &c, CUfunction stamp, Fixture &f)
{
    const bool striped = c.stride != 0;
    f.banks = true;
    f.file_page_stride = std::max(1u, c.stride);
    Pool pool{20000, 768000000000ULL};
    if (striped)
        pool.interleaved_stacks = 8;
    std::vector<void *> args{&f.data, &f.out};
    const auto native = f.launch(RunMode::Native, "copy_pair", 1, 32, args);
    f.configure(pool, false, fs::Mode::Apply, {{0, 1}, {1, 1}});
    f.launch(RunMode::Apply, "copy_pair", 1, 32, args);
    auto d = f.configure(pool, false, fs::Mode::Apply, {{0, 1}, {1, 1}});
    if (c.hbm)
        f.place_in_hbm(std::array<unsigned, 1>{1});
    auto q = fs::queue_shape(fs::wait_view(d, {.banks = true, .hbm_pages = c.hbm}));
    require(q.turn && q.bank_mask && q.take && q.service == 2500 && (q.stack_turn != 0) == striped,
            "invalid shape");
    const unsigned n = 2 - c.hbm;
    // Absolute device time in ns. Every word is busy before the warp arrives.
    // A waiting bank can cover the transfer of a later group only in "covered".
    const U base = (now(stamp, f.out) & ~U{7}) + 30'000'000;
    const U all = base + 2'000'000, stack = base + 4'000'000;
    const U cover = c.covered ? base + 4'000'000 : base + 1'000'000;
    Matrix wait0{}, all0{}, stack0{};
    for (unsigned i = 0; i < wait0.size(); i++) {
        wait0[i][0] = base * 8;
        all0[i][0] = all * 8;
        all0[i][1] = cover;
        stack0[i][0] = stack * 8;
    }
    auto put_q = [&](U off, const auto &data) {
        ck(cuMemcpyHtoD(f.area + off, &data, sizeof(data)), "seed queue");
    };
    put_q(offsetof(fs::Area, wait_queue), wait0);
    put_q(offsetof(fs::Area, all_queue), all0);
    put_q(offsetof(fs::Area, stack_queue), stack0);
    if (c.busy)
        put_q(offsetof(fs::Area, bank_tail), U(8 * (base + 1'000'000)));
    require(now(stamp, f.out) + 10'000'000 < base, "backlog expired before launch");
    const auto act = f.launch(RunMode::Apply, "copy_pair", 1, 32, args);
    auto get_q = [&](U off, auto &data) { ck(cuMemcpyDtoH(&data, f.area + off, sizeof(data)), "read queue"); };
    Matrix wait1{}, all1{}, stack1{};
    get_q(offsetof(fs::Area, wait_queue), wait1);
    get_q(offsetof(fs::Area, all_queue), all1);
    get_q(offsetof(fs::Area, stack_queue), stack1);
    fs::PageState pages[2]{};
    ck(cuMemcpyDtoH(pages, f.states, sizeof(pages)), "read page states");
    // Count new reservations in units of 1/8 ns. Every HBF page advances
    // the full queue. Only independent pages retain their provisional slots.
    U dw = 0, da = 0, ds = 0, publication = 0;
    bool monotone = true;
    for (unsigned i = 0; i < wait0.size(); i++) {
        const U w = wait1[i][0] - wait0[i][0], a = all1[i][0] - all0[i][0], s = stack1[i][0] - stack0[i][0];
        monotone &= w <= n * q.turn && a <= n * q.turn && s <= n * q.stack_turn;
        dw += w;
        da += a;
        ds += s;
        publication = std::max(publication, all1[i][1]);
        if (w || a || s)
            std::cout << " word=" << i << " wait=" << w << " all=" << a << " stack=" << s;
    }
    std::cout << " pages=" << act.record.pages << " expected=" << n << " turn=" << q.turn
              << " stack_turn=" << q.stack_turn;
    bool ok = act.out == native.out && act.record.pages == n && monotone;
    // The two sites share a pool reservation. On a striped pool they take
    // one turn each on the same stack or one turn on each of two stacks.
    const U target = deadline(c.covered ? base : all, n, q.turn);
    for (unsigned i = 0; i < n; i++) {
        const U expected = striped ? deadline(stack, 1 + (i == 1 && c.stride == 8), q.stack_turn) : target;
        const auto ready = pages[i].ready;
        std::cout << " page" << i << "_ns_error=" << difference(ready, expected);
        ok &= (ready & fs::kReadyFlag) && valid(da, n, q.turn, ready, expected);
    }
    if (c.hbm)
        ok &= pages[1].epoch == fs::kNever;
    ok &= dw == (n - c.busy) * q.turn && ds == n * q.stack_turn;
    const U expected_pub =
        (striped ? stack : all) + ((U(striped ? q.stack_turn : n * q.turn) + 32) >> 6) * 8 + 20000;
    const auto pub_error = c.busy
                               ? static_cast<std::int64_t>(publication) - static_cast<std::int64_t>(expected_pub)
                               : static_cast<std::int64_t>(publication) - static_cast<std::int64_t>(cover);
    std::cout << " cover_ns_error=" << pub_error << std::endl;
    ok &= pub_error == 0;
    require(ok, "accounting / deadline mismatch");
}

// Page 0 is in flash and page 1 in HBM, both on stack 0. The queues are busy
// before the launch, HBF's at another time than that of HBM's own share.
struct NativeCase {
    const char *name;
    U bandwidth;          // of HBF on the eight stacks
    U native_ps;          // 0: HBM is only counted
    bool shared, zero;
};
void run_native(const NativeCase &c, CUfunction stamp, Fixture &f)
{
    f.banks = true;
    f.file_page_stride = 8;
    f.native_pages = {1};
    f.native_ps = c.native_ps;
    f.native_shared = c.shared;
    Pool pool{20000, c.bandwidth};
    pool.interleaved_stacks = 8;
    std::vector<void *> args{&f.data, &f.out};
    const auto native = f.launch(RunMode::Native, "copy_pair", 1, 32, args);
    f.configure(pool, c.zero, fs::Mode::Apply, {{0, 1}, {1, 1}});
    f.launch(RunMode::Apply, "copy_pair", 1, 32, args);
    const auto d = f.configure(pool, c.zero, fs::Mode::Apply, {{0, 1}, {1, 1}});
    const auto view = fs::wait_view(d, {.zero_injected = c.zero, .banks = true, .native = true,
                                        .native_ps = c.native_ps, .native_shared = c.shared});
    require(view.stack_turn && (view.native_turn != 0) == (c.native_ps != 0) && view.native_word == (c.shared ? 0u : 8u),
            "invalid native view");
    const U base = (now(stamp, f.out) & ~U{7}) + 30'000'000;
    const U stack = base + 4'000'000, own = base + 2'000'000;
    Matrix before{}, after{};
    for (auto &line : before) {
        line[0] = stack * 8;
        for (unsigned i = 1; i <= 8; i++)
            line[i] = own * 8;
    }
    ck(cuMemcpyHtoD(f.area + offsetof(fs::Area, stack_queue), &before, sizeof(before)), "seed queue");
    const auto counts0 = f.wait_counts();
    const auto act = f.launch(RunMode::Apply, "copy_pair", 1, 32, args);
    ck(cuMemcpyDtoH(&after, f.area + offsetof(fs::Area, stack_queue), sizeof(after)), "read queue");
    fs::PageState pages[2]{};
    ck(cuMemcpyDtoH(pages, f.states, sizeof(pages)), "read page states");
    // The HBM page's lines and the time of the latest (WaitView::native_lines).
    U lines = 0;
    fs::PageState line{};
    ck(cuMemcpyDtoH(&lines, view.native_lines + 8, 8), "read lines");
    ck(cuMemcpyDtoH(&line, view.native_lines + (view.pages + 1) * 8, 8), "read ready time of lines");
    std::vector<U> banks(8192);
    ck(cuMemcpyDtoH(banks.data(), f.area + offsetof(fs::Area, bank_tail), banks.size() * 8), "read banks");
    const auto counts = f.wait_counts();
    U hbf = 0, hbm = 0;
    for (unsigned i = 0; i < before.size(); i++) {
        hbf += after[i][0] - before[i][0];
        for (unsigned j = 1; j <= 8; j++)
            hbm += after[i][j] - before[i][j];
    }
    const auto busy_banks = std::count_if(banks.begin(), banks.end(), [](U t) { return t != 0; });
    std::cout << " hbf=" << hbf << " hbm=" << hbm << " turns=" << view.stack_turn << "," << view.native_turn
              << " banks=" << busy_banks;
    bool ok = act.out == native.out && counts[fs::kWaitCountPages] - counts0[fs::kWaitCountPages] == 1 &&
              counts[fs::kWaitCountHits] - counts0[fs::kWaitCountHits] == 1 && pages[1].epoch != pages[0].epoch &&
              lines == ((U(pages[0].epoch) << 32) | 1U);
    // The copies read 512 bytes of the page, its first part, which takes what the division by eight leaves.
    const U part = view.native_turn / fs::kNativeParts, first_part = part + view.native_turn % fs::kNativeParts;
    const U take = c.zero ? 0 : 1;
    ok &= hbf == take * (view.stack_turn + (c.shared ? first_part : 0)) && hbm == (c.shared ? 0 : take * first_part);
    ok &= c.zero || busy_banks == 1;  // of page 0
    // Units of 8 ns. The flash page senses for 20 us behind its turn; the HBM page leaves with its turn.
    const auto end = [](U start_ns, U turn) { return ((start_ns >> 3) + ((turn + 32) >> 6)) & 0x7fffffffULL; };
    const auto near = [](U actual, U expected) { const auto e = difference(actual, expected); return e >= -8 && e <= 8; };
    const U ready0 = pages[0].ready, ready1 = line.ready;
    if (!c.zero) {
        const U one = end(stack, view.stack_turn), two = end(stack, view.stack_turn + (c.shared ? part : 0));
        // One queue: the warp's two requests may reach it in either order.
        const bool first = near(ready0, one + 2500) && (!c.shared || near(ready1, two));
        ok &= first || (c.shared && near(ready0, two + 2500) && near(ready1, end(stack, part)));
        if (c.shared) {}
        else if (c.native_ps) ok &= near(ready1, end(own, part));
        else ok &= line.epoch == 0;  // only counted: no time to wait for
    }
    std::cout << " hbf_ready_ns=" << difference(ready0, stack >> 3) << " hbm_ready_ns=" << difference(ready1, stack >> 3) << std::endl;
    require(ok, "native accounting / deadline mismatch");
}

// HBM serves the lines that blocks ask for, so blocks that read at the same time share a stack and end together, as
// they do natively. A page is not theirs at the first touch: that is how flash delivers.
void run_native_share(Fixture &f)
{
    constexpr unsigned blocks = 64;
    constexpr U page_ps = 8'000'000;  // eight pages on each of eight stacks: 64 us
    f.banks = true;
    f.file_page_stride = 1;
    f.native_pages = {0};
    f.native_shared = false;
    Pool pool{20000, 8ULL * 4096 * 1'000'000'000'000ULL / page_ps};
    pool.interleaved_stacks = 8;
    std::vector<void *> args{&f.data, &f.out};
    const auto run = [&](U native_ps, bool zero) {
        f.native_ps = native_ps;
        f.configure(pool, zero, fs::Mode::Apply, {{0, blocks}, {blocks, 1}});
        f.launch(RunMode::Apply, "copy_steps", blocks, 32, args);
        const auto counts0 = f.wait_counts();
        const auto r = f.launch(RunMode::Apply, "copy_steps", blocks, 32, args);
        require(f.wait_counts()[fs::kWaitCountHits] - counts0[fs::kWaitCountHits] == blocks, "HBM pages are counted once");
        unsigned first_end = ~0U, last_end = 0;
        for (unsigned b = 0; b < blocks; b++) {
            const unsigned end = r.out[2 * b + 1] - r.out[0];
            first_end = std::min(first_end, end);
            last_end = std::max(last_end, end);
        }
        std::cout << " " << (native_ps ? zero ? "zero" : "reserve" : "count") << "=" << first_end << ".." << last_end << "ns";
        return std::pair{first_end, last_end};
    };
    const auto free = run(0, false), zero = run(page_ps, true), held = run(page_ps, false);
    require(free.second < 40'000 && zero.second < 40'000, "waits without a share");
    require(held.second >= 62'000 && held.second < 75'000, "the share does not hold the stack");
    require(held.first >= 48'000, "a block had its page before the others had theirs");
}
} // namespace
int main(int argc, char **argv)
try {
    if (argc == 3 && std::string(argv[1]) == "--emit") {
        emit(argv[2]);
        return 0;
    }
    require(argc == 1, "usage: wait_bank_floor_live_test [--emit DIRECTORY]");
    int devices = 0;
    if (cuInit(0) != CUDA_SUCCESS || cuDeviceGetCount(&devices) != CUDA_SUCCESS || devices == 0) {
        std::puts("SKIP: no CUDA device");
        return 77;
    }
    CUdevice device;
    CUcontext context;
    ck(cuDeviceGet(&device, 0), "device");
    ck(cuCtxCreate(&context, nullptr, 0, device), "context");
    CUmodule timer;
    CUfunction stamp;
    ck(cuModuleLoadData(&timer, (header() + stamp_ptx).c_str()), "timer module");
    ck(cuModuleGetFunction(&stamp, timer, "stamp"), "stamp");
    int bad = 0;
    for (bool striped : {false, true}) {
        Fixture f(request(striped));
        require(f.waits, "no wait module");
        for (const Case &c : {Case{"early", 0, false, false, false}, Case{"covered", 0, false, false, true},
                              Case{"busy", 0, false, true, false}, Case{"side", 0, true, false, false},
                              Case{"same", 8, false, false, false}, Case{"same_busy", 8, false, true, false},
                              Case{"split", 1, false, true, false}, Case{"same_side", 8, true, false, false}}) {
            if ((c.stride != 0) != striped)
                continue;
            std::cout << c.name << std::flush;
            try {
                run_case(c, stamp, f);
                std::cout << "PASS " << c.name << std::endl;
            } catch (const std::exception &e) {
                std::cerr << "FAIL " << c.name << ": " << e.what() << std::endl;
                ++bad;
            }
        }
    }
    {
        Fixture f(Fixture::wait_request(header() + copy_ptx, {.stacks = true, .banks = true, .native = true}));
        require(f.waits, "no wait module");
        constexpr U half = 768000000000ULL;
        for (const NativeCase &c : {NativeCase{"hbm_count", half, 0, false, false}, NativeCase{"hbm_reserve", half, 42667, false, false},
                                    NativeCase{"hbm_borrow", 2 * half, 21334, true, false},
                                    NativeCase{"hbm_reserve_zero", half, 42667, false, true}}) {
            std::cout << c.name << std::flush;
            try {
                run_native(c, stamp, f);
                std::cout << "PASS " << c.name << std::endl;
            } catch (const std::exception &e) {
                std::cerr << "FAIL " << c.name << ": " << e.what() << std::endl;
                ++bad;
            }
        }
    }
    {
        std::cout << "hbm_share" << std::flush;
        try {
            Fixture f(Fixture::wait_request(header() + steps_ptx, {.stacks = true, .banks = true, .native = true}));
            require(f.waits, "no wait module");
            run_native_share(f);
            std::cout << "PASS hbm_share" << std::endl;
        } catch (const std::exception &e) {
            std::cerr << "FAIL hbm_share: " << e.what() << std::endl;
            ++bad;
        }
    }
    cuModuleUnload(timer);
    cuCtxDestroy(context);
    return bad != 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    return 2;
}
