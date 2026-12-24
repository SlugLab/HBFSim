#include "../../experiments/pim_pool/cluster.hpp"
#include <functional>
#include <iostream>
#include <sstream>
using namespace hbfsim::pim;
using namespace hbfsim::pim::cluster;

#define CHECK(x)                                                               \
  if (!(x))                                                                    \
  throw std::runtime_error("line " + std::to_string(__LINE__) + ": " #x)

static void reject(const std::function<void()> &f, int line) {
  try {
    f();
  } catch (const std::invalid_argument &) {
    return;
  }
  throw std::runtime_error("accepted at line " + std::to_string(line));
}
#define REJECT(x) reject([&] { x; }, __LINE__)

// One layer, one expert. Every duration below is a round number of ns.
static Options tiny() {
  Options o;
  o.pool.hidden = o.pool.width = 128;
  o.pool.k = o.pool.experts = o.pool.layers = o.pool.stacks = 1;
  o.pool.weight_block_bytes = 64;
  o.pool.bw = o.pool.ops = 98304000000ULL; // read 1000 ns, multiply 1000 ns
  o.pool.link = o.pool.fabric = 1000000000;
  o.pool.rtt = 1000;
  o.constant = 1;
  o.steps = 1;
  o.warm = 0;
  o.hosts = 2;
  o.split = false;
  return o;
}
static Timing times(U attention, U half, U full) {
  Timing t;
  t.add(1, attention, half, full);
  t.add(128, attention, half, full);
  return t;
}
static Routes one_route() {
  Routes r(1, 1, 1);
  r.add(0, 0, 0, {0});
  r.finish();
  return r;
}
// Eight experts per token, 48 layers, deterministic and not uniform.
static Routes qwen_routes() {
  Routes r(48, 128, 8);
  for (U l = 0; l < 48; ++l)
    for (U step = 0; step < 4; ++step)
      for (U row = 0; row < 16; ++row) {
        std::vector<unsigned> e;
        for (U i = 0; e.size() < 8; ++i) {
          U h = mix(l * 7919 + step * 131 + row * 17 + i);
          unsigned x = unsigned(h % (h % 3 ? 128 : 32));
          if (std::find(e.begin(), e.end(), x) == e.end())
            e.push_back(x);
        }
        r.add(step, l, row, e);
      }
  r.finish();
  return r;
}
static Options qwen(U batch, U hosts, U stacks, U steps) {
  Options o;
  o.pool.weight_block_bytes = 64;
  o.pool.ops = 1500000000000ULL;
  o.pool.stacks = stacks;
  o.hosts = hosts;
  o.constant = batch;
  o.steps = steps;
  o.warm = 0;
  return o;
}
static Timing qwen_times() {
  Timing t;
  t.add(1, 110000, 35000, 50000);
  t.add(16, 130000, 120000, 210000);
  t.add(128, 270000, 400000, 750000);
  return t;
}

static void two_hosts_queue() {
  auto o = tiny();
  auto r = run(o, one_route(), times(100, 50, 90), {});
  // Host 0: attention 100, ingress 260, half trip 500, fanout 256, page fill
  // 4000 plus 1000 service, reduction 512, egress 256, half trip 500.
  // Host 1: its command waits for the stack until 6116.
  CHECK(r.tokens == 2);
  CHECK(r.percentile(0.5) == 7384);
  CHECK(r.percentile(1) == 12384);
  o.mode = Mode::own;
  o.own_link = o.pool.link;
  o.own_rtt = o.pool.rtt;
  auto p = run(o, one_route(), times(100, 50, 90), {});
  CHECK(p.percentile(1) == 7384 && p.stacks == 2 && r.stacks == 1);
  // Its own link and round trip: 130, 50, 256, 5000, 512, 128, 50.
  o.own_link = 2 * o.pool.link;
  o.own_rtt = 100;
  CHECK(run(o, one_route(), times(100, 50, 90), {}).percentile(1) == 6226);
  o.mode = Mode::ideal;
  CHECK(run(o, one_route(), times(100, 50, 90), {}).percentile(1) == 150);
  o.mode = Mode::gpu;
  CHECK(run(o, one_route(), times(100, 50, 90), {}).percentile(1) == 190);
}
static void cohorts_share_one_gpu_in_order() {
  auto o = tiny();
  o.hosts = 1;
  o.constant = 2;
  o.cohorts = 2;
  o.mode = Mode::gpu;
  auto r = run(o, one_route(), times(100, 50, 60), {});
  // Attention 0-100 and 100-200, experts 200-260 and 260-320.
  CHECK(r.percentile(0.5) == 260 && r.percentile(1) == 320);
}
static void arms_agree() {
  auto routes = qwen_routes();
  auto t = qwen_times();
  for (U batch : {1, 7, 16, 40}) {
    auto o = qwen(batch, 1, 3, 4);
    o.own_link = o.pool.link;
    o.own_rtt = o.pool.rtt;
    auto pool = run(o, routes, t, {});
    o.mode = Mode::own;
    auto own = run(o, routes, t, {});
    CHECK(pool.intervals == own.intervals && pool.bytes == own.bytes);
    o.mode = Mode::ideal;
    auto ideal = run(o, routes, t, {});
    for (double p : {0.5, 0.99, 1.0})
      CHECK(ideal.percentile(p) <= pool.percentile(p) &&
            ideal.percentile(p) <= own.percentile(p));
  }
}
static void work_is_conserved() {
  auto routes = qwen_routes();
  for (U cohorts : {1, 2}) {
    auto o = qwen(16, 4, 8, 5);
    o.split = false;
    o.cohorts = cohorts;
    auto a = run(o, routes, qwen_times(), {});
    o.mode = Mode::own;
    o.pool.stacks = 2;
    auto b = run(o, routes, qwen_times(), {});
    CHECK(a.stacks == 8 && b.stacks == 8);
    CHECK(a.ops == 4 * 5 * 48 * 16 * 8 * 6 * 2048 * U(384));
    CHECK(a.ops == b.ops && a.bytes == b.bytes && a.unique == b.unique);
    CHECK(a.wire == b.wire && a.wire == 4 * 5 * 48 * 16 * U(4096 + 32 + 4096));
    CHECK(a.commands == b.commands && a.commands == 4 * 5 * 48 * cohorts);
    CHECK(a.tokens == b.tokens && a.tokens == 4 * 5 * 16);
  }
}
static void idle_neighbours_change_nothing() {
  std::vector<Request> req;
  for (U i = 0; i < 6; ++i)
    req.push_back({i * 3000, 5, -1});
  Options o = qwen(0, 1, 4, 0);
  o.span = 2000000000;
  auto alone = run(o, qwen_routes(), qwen_times(), req);
  CHECK(alone.tokens == 30);
  // Sticky placement: the children of request 0 all follow it to host 0.
  for (U i = 1; i < 6; ++i)
    req[i].parent = 0;
  o.hosts = 8;
  o.sticky = true;
  auto shared = run(o, qwen_routes(), qwen_times(), req);
  CHECK(shared.intervals == alone.intervals && shared.busiest == 8);
}
static void least_loaded_host_takes_the_next_request() {
  // Requests 0 and 1 occupy hosts 0 and 1. Request 1 is short, so request 2
  // goes to host 1 although host 0 comes first.
  std::vector<Request> req{{0, 100, -1}, {1, 1, -1}, {50000, 100, -1}};
  Options o = qwen(0, 2, 4, 0);
  o.span = 1000000000;
  o.mode = Mode::gpu;
  auto r = run(o, qwen_routes(), qwen_times(), req);
  CHECK(r.peak == 1 && r.arrived == 3 && r.busiest < 1.01);
}
static void a_board_for_two_hosts() {
  auto o = qwen(16, 4, 3, 3);
  o.mode = Mode::own;
  o.share = 2;
  auto r = run(o, qwen_routes(), qwen_times(), {});
  CHECK(r.stacks == 6);
  o.share = 4;
  o.own_link = o.pool.link;
  o.own_rtt = o.pool.rtt;
  auto all = run(o, qwen_routes(), qwen_times(), {});
  o.mode = Mode::pool;
  CHECK(all.intervals == run(o, qwen_routes(), qwen_times(), {}).intervals);
  o.share = 3;
  o.mode = Mode::own;
  REJECT(run(o, qwen_routes(), qwen_times(), {}));
}
static void admission_is_reported() {
  auto o = tiny();
  o.hosts = 1;
  o.constant = o.steps = 0;
  o.cap = 1;
  o.span = 1000;
  o.mode = Mode::gpu;
  std::vector<Request> req{{0, 2, -1}, {0, 1, -1}, {0, 50, -1}};
  auto r = run(o, one_route(), times(60, 10, 40), req);
  // Steps last 100 ns: request 0 runs 0-200, 1 runs 200-300, 2 is cut off.
  CHECK(r.arrived == 3 && r.finished == 2 && r.running == 1 && r.waiting == 0);
  CHECK(r.queued == 2 && r.worst_wait == 300 && r.tokens == 10);
  CHECK(r.offered == 53);
  o.cap = 200;
  REJECT(run(o, one_route(), times(60, 10, 40), req)); // beyond the table
}
static void load_shapes() {
  std::vector<Request> req;
  for (U i = 0; i < 40; ++i)
    req.push_back({i * 50000, 1 + (i * 7) % 5, -1});
  Options o = qwen(0, 4, 8, 0);
  o.span = 2000000000;
  o.shape = Shape::same;
  o.mode = Mode::gpu;
  auto same = run(o, qwen_routes(), qwen_times(), req);
  CHECK(same.arrived == 40 && same.busiest == 1);
  o.shape = Shape::shift;
  auto shift = run(o, qwen_routes(), qwen_times(), req);
  CHECK(shift.arrived == 40 && shift.offered == same.offered);
  o.shape = Shape::trace;
  auto plain = run(o, qwen_routes(), qwen_times(), req);
  CHECK(plain.arrived == 40);
  // The window starts at skip and wraps at the end of the trace.
  o.skip = 1000000;
  o.period = 2000000;
  CHECK(run(o, qwen_routes(), qwen_times(), req).arrived == 40);
  o.span = 1000000000;
  CHECK(run(o, qwen_routes(), qwen_times(), req).arrived == 20);
  o.rate = 2;
  CHECK(run(o, qwen_routes(), qwen_times(), req).arrived == 40);
}
static void fractional_boards() {
  Config c;
  c.ops = 1500000000000ULL;
  c.weight_block_bytes = 64;
  auto whole = fraction(c, 16, false);
  CHECK(whole.stacks == 2 && whole.ops == c.ops && whole.bw == c.bw &&
        whole.planes == c.planes && whole.capacity == c.capacity);
  auto nine = fraction(c, 9, false); // two stacks at 9/16 of the full rate
  CHECK(nine.stacks == 2 && nine.ops == c.ops * 9 / 16 &&
        nine.bw == c.bw * 9 / 16 && nine.planes == c.planes * 9 / 16 &&
        nine.capacity == c.capacity * 9 / 16);
  auto small = fraction(c, 9, true); // nine devices at 1/8 of the full rate
  CHECK(small.stacks == 9 && small.ops == c.ops / 8 && small.bw == c.bw / 8 &&
        small.planes == c.planes / 8 && small.capacity == c.capacity / 8);
  auto pair = fraction(c, 24, false, 2); // an even number of stacks for 3.0
  CHECK(pair.stacks == 4 && pair.ops == c.ops * 3 / 4 &&
        pair.capacity == c.capacity * 3 / 4);
  CHECK(fraction(c, 16, false, 2).stacks == 2 &&
        fraction(c, 17, false, 2).stacks == 4);
  auto fine = fraction(c, 65, false, 1, 64); // 1/64 above one stack
  CHECK(fine.stacks == 2 && fine.ops == c.ops * 65 / 128 &&
        fraction(c, 64, false, 1, 64).ops == c.ops &&
        fraction(c, 72, false, 1, 64).ops == nine.ops);
  REJECT(fraction(c, 8, false, 1, 0));
  REJECT(fraction(c, 0, false));
  REJECT(fraction(c, 8, true, 2));
}
static void copies_that_fit() {
  Config c; // One copy needs two stacks here.
  c.hidden = 3584, c.width = 1536, c.k = 16, c.experts = 896, c.layers = 92;
  c.capacity = 460800000000ULL;
  c.stacks = 6;
  CHECK(copies(c).groups == 2);
  c.stacks = 9;
  CHECK(copies(c).groups == 3);
  c.stacks = 1;
  REJECT(copies(c));
}
static bool same(const Receipt &a, const Receipt &b) {
  return a.ready == b.ready && a.finish == b.finish && a.ops == b.ops &&
         a.in == b.in && a.out == b.out && a.unique == b.unique &&
         a.tiles == b.tiles && a.physical == b.physical;
}
// The event loop uses FastPool. It must return what Pool returns, command
// after command, on idle and on busy stacks.
static void fast_pool_equals_pool() {
  U seed = 1, commands = 0;
  for (U trial = 0; trial < 160; ++trial) {
    auto draw = [&](U n) { return mix(++seed) % n; };
    Config c;
    c.groups = 1 + draw(3);
    c.stacks = c.groups * (1 + draw(draw(2) ? 40 : 8));
    c.width = 128 * (1 + draw(12));
    c.experts = 16 + draw(900);
    c.k = 1 + draw(16);
    c.weight_block_bytes = draw(2) ? 17 : 64;
    c.ops = 1 + draw(20) * 700000000000ULL + 500000000000ULL;
    c.fabric = 250000000000ULL << draw(4);
    c.sram = draw(2) ? 4194304 : 262144; // the small one cuts tiles
    c.capacity = UINT64_MAX;
    Pool slow(c);
    FastPool fast(c);
    U at = 0;
    for (U i = 0; i < 12; ++i, ++commands) {
      Rows rows(1 + draw(70));
      std::vector<std::vector<std::uint16_t>> ids(rows.size());
      std::vector<const std::uint16_t *> p;
      U narrow = draw(3) ? c.experts : c.k + 1 < c.experts ? c.k + 1 : c.experts;
      for (size_t r = 0; r < rows.size(); ++r) {
        while (rows[r].size() < c.k)
          if (unsigned e = unsigned(draw(narrow));
              std::find(rows[r].begin(), rows[r].end(), e) == rows[r].end())
            rows[r].push_back(e);
        ids[r].assign(rows[r].begin(), rows[r].end());
        p.push_back(ids[r].data());
      }
      at += draw(3) ? draw(100000) : draw(20000000);
      const bool split = draw(4);
      CHECK(same(slow.issue(at, rows, true, split), fast.issue(at, p, split)));
    }
  }
  CHECK(commands == 1920);
  Config c;
  c.stacks = 0;
  REJECT(FastPool{c});
  c.stacks = 1;
  c.sram = 1;
  REJECT(FastPool{c});
  c.sram = 4194304;
  c.capacity = 1;
  REJECT(FastPool{c});
}
// A box for two hosts with one shared link, or with one cable per host.
static void a_cable_for_every_host() {
  auto o = tiny();
  o.pool.stacks = 2;
  o.pool.fabric = 1000000000000ULL; // 1 ns to fan out, 1 ns to reduce
  o.mode = Mode::own;
  o.share = 2;
  o.own_link = o.pool.link;
  o.own_rtt = o.pool.rtt;
  auto t = times(100, 50, 90);
  // Host 0: 260 in, 500, 1, 5000, 1, 256 out, 500 after its attention.
  // Host 1 waits 260 for the shared link.
  auto r = run(o, one_route(), t, {});
  CHECK(r.percentile(.5) == 6618 && r.percentile(1) == 6878);
  // With its own cable it only waits 1 ns for the shared fabric.
  o.cables = true;
  r = run(o, one_route(), t, {});
  CHECK(r.percentile(.5) == 6618 && r.percentile(1) == 6619);
}
static Routes two_layers() {
  Routes r(2, 1, 1);
  r.add(0, 0, 0, {0});
  r.add(0, 1, 0, {0});
  r.finish();
  return r;
}
// Attention per part, one command per part, one GPU half for the whole batch.
static void parts_overlap_attention_and_board() {
  auto o = tiny();
  o.hosts = 1;
  o.constant = 2;
  o.pool.layers = 2;
  o.pool.tr = 1;
  o.pool.rtt = 0;
  o.pool.link = o.pool.fabric = 1000000000000000ULL; // 1 ns per transfer
  Timing t;
  t.add(1, 1000, 500, 900);
  t.add(2, 2000, 1000, 1800);
  // One batch: attention 2000, then the board 2005 beside the half 1000.
  auto whole = run(o, two_layers(), t, {});
  CHECK(whole.percentile(1) == 2 * 4005);
  // Two parts, first layer: attention 0-1000 and 1000-2000, replies at 2005
  // and 3006, merged half 2000-3000. Second layer: attention 3000-4000 and
  // 4000-5000, half until 6000, replies at 5005 and 6006.
  o.parts = 3;
  auto cut = run(o, two_layers(), t, {});
  CHECK(cut.percentile(1) == 6006 && cut.tokens == 2);
  CHECK(cut.ops == whole.ops && cut.commands == 2 * whole.commands);
  // Attention that does not shrink with the batch: cutting it costs time, so
  // the step stays whole.
  Timing fixed;
  fixed.add(1, 9000, 500, 900);
  fixed.add(2, 9000, 1000, 1800);
  auto a = run(o, two_layers(), fixed, {});
  o.parts = 1;
  CHECK(a.intervals == run(o, two_layers(), fixed, {}).intervals);
}
static void parts_need_a_board() {
  auto o = qwen(16, 2, 2, 3);
  for (auto mode : {Mode::gpu, Mode::ideal}) {
    o.mode = mode;
    o.parts = 1;
    auto a = run(o, qwen_routes(), qwen_times(), {});
    o.parts = 3;
    CHECK(a.intervals == run(o, qwen_routes(), qwen_times(), {}).intervals);
  }
  o.mode = Mode::own;
  auto cut = run(o, qwen_routes(), qwen_times(), {});
  o.parts = 1;
  auto whole = run(o, qwen_routes(), qwen_times(), {});
  CHECK(cut.ops == whole.ops && cut.wire == whole.wire &&
        cut.tokens == whole.tokens);
}
static void a_request_leaves_a_busy_home() {
  std::vector<Request> req{{0, 100, -1}};
  for (U i = 1; i < 5; ++i)
    req.push_back({i * 1000, 100, 0});
  Options o = qwen(0, 2, 4, 0);
  o.span = 1000000000;
  o.mode = Mode::gpu;
  o.sticky = true;
  CHECK(run(o, qwen_routes(), qwen_times(), req).peak == 5);
  // Loads 1:0, 2:0, then 2:1 because home is two ahead, 3:1, 3:2.
  o.spill = 2;
  CHECK(run(o, qwen_routes(), qwen_times(), req).peak == 3);
}
static void route_table() {
  auto r = qwen_routes();
  // One request walks the recorded steps of one sequence, in every layer.
  U t = r.token(5, 0);
  CHECK(r.token(5, 1) == (t + 1) % r.size() && r.size() == 64);
  auto [drawn, recorded] = r.overlap(16, 50);
  CHECK(drawn > 8 && recorded > 8 && drawn <= 128 && recorded <= 128);
  auto [one, single] = r.overlap(1, 50);
  CHECK(one == 8 && single == 8);
  std::istringstream good("step,layer,row,e0\n0,0,0,0\n");
  CHECK(read_routes(good, 1, 1, 1).size() == 1);
  for (auto bad : {"", "step,layer,row,e0\n", "step,layer,row,e1\n0,0,0,0\n",
                   "step,layer,row,e0\n0,0,0,1\n", // expert out of range
                   "step,layer,row,e0\n0,1,0,0\n", // layer out of range
                   "step,layer,row,e0\n0,0,0\n", "step,layer,row,e0\n0,0,0,x\n",
                   "step,layer,row,e0\n0,0,0,0,0\n",
                   "step,layer,row,e0\n0,0,0,-1\n",
                   "step,layer,row,e0\n0,0,0,0\n0,0,0,0\n"}) {
    std::istringstream in(bad);
    REJECT(read_routes(in, 1, 1, 1));
  }
  Routes dup(1, 4, 2);
  REJECT(dup.add(0, 0, 0, {1, 1}));
  Routes gap(2, 1, 1); // a token without a route in layer 1
  gap.add(0, 0, 0, {0});
  REJECT(gap.finish());
}
static void tables() {
  std::istringstream t("batch,attn_ns,half_ns,full_ns\n2,10,20,40\n4,20,30,60\n");
  auto x = read_timing(t);
  CHECK(x.get(1, Work::attention) == 10 && x.get(3, Work::half) == 25 &&
        x.get(4, Work::full) == 60);
  REJECT(x.get(5, Work::half));
  for (auto bad : {"batch,attn_ns,half_ns,full_ns\n",
                   "batch,attn_ns,half_ns\n1,2,3\n",
                   "batch,attn_ns,half_ns,full_ns\n1,2,3,-4\n",
                   "batch,attn_ns,half_ns,full_ns\n1,2,3,4\n1,2,3,4\n"}) {
    std::istringstream in(bad);
    REJECT(read_timing(in));
  }
  std::istringstream q("arrival_us,input,output,parent\n5,9,3,-1\n6,9,3,0\n");
  auto r = read_requests(q);
  CHECK(r.size() == 2 && r[1].at == 6 && r[1].output == 3 && r[1].parent == 0);
  for (auto bad : {"arrival_us,input,output,parent\n5,9,3,0\n",
                   "arrival_us,input,output,parent\n5,9,0,-1\n",
                   "arrival_us,input,output,parent\n5,9,3,-1\n4,9,3,-1\n",
                   "arrival_us,input,output,parent\n5,9,3,-2\n"}) {
    std::istringstream in(bad);
    REJECT(read_requests(in));
  }
}
static void bad_options() {
  auto go = [](auto change) {
    auto o = qwen(4, 2, 2, 1);
    change(o);
    run(o, qwen_routes(), qwen_times(), {});
  };
  go([](Options &) {});
  REJECT(go([](Options &o) { o.hosts = 0; }));
  REJECT(go([](Options &o) { o.cohorts = 0; }));
  REJECT(go([](Options &o) { o.cohorts = 3; })); // 4 tokens do not divide by 3
  REJECT(go([](Options &o) { o.constant = 0; })); // no load at all
  REJECT(go([](Options &o) { o.rate = 0; }));
  REJECT(go([](Options &o) { o.jitter = 1; }));
  REJECT(go([](Options &o) { o.parts = 0; }));
  REJECT(go([](Options &o) { o.parts = 2, o.cohorts = 2; }));
}
static void repeatable() {
  std::vector<Request> req;
  for (U i = 0; i < 200; ++i)
    req.push_back({i * 9000, 1 + mix(i) % 60, i % 3 ? long(i / 2) : -1});
  Options o = qwen(0, 4, 6, 0);
  o.span = 1500000000;
  o.jitter = 0.05;
  for (bool sticky : {false, true}) {
    o.sticky = sticky;
    auto a = run(o, qwen_routes(), qwen_times(), req);
    auto b = run(o, qwen_routes(), qwen_times(), req);
    CHECK(a.intervals == b.intervals && a.bytes == b.bytes);
    CHECK(a.arrived == a.finished + a.running + a.waiting);
  }
}

int main() {
  int failed = 0;
#define TEST(f)                                                                \
  try {                                                                        \
    f();                                                                       \
    std::cout << "pass " #f "\n";                                              \
  } catch (const std::exception &e) {                                          \
    ++failed;                                                                  \
    std::cout << "FAIL " #f " " << e.what() << '\n';                           \
  }
  TEST(two_hosts_queue)
  TEST(cohorts_share_one_gpu_in_order)
  TEST(arms_agree)
  TEST(work_is_conserved)
  TEST(idle_neighbours_change_nothing)
  TEST(least_loaded_host_takes_the_next_request)
  TEST(a_board_for_two_hosts)
  TEST(admission_is_reported)
  TEST(load_shapes)
  TEST(fractional_boards)
  TEST(copies_that_fit)
  TEST(fast_pool_equals_pool)
  TEST(a_cable_for_every_host)
  TEST(parts_overlap_attention_and_board)
  TEST(parts_need_a_board)
  TEST(a_request_leaves_a_busy_home)
  TEST(route_table)
  TEST(tables)
  TEST(bad_options)
  TEST(repeatable)
  return failed != 0;
}
