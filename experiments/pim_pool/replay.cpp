#include <fstream>
#include <hbfsim/pim_pool.hpp>
#include <iostream>
#include <sstream>
using namespace hbfsim::pim;
using Trace = std::vector<Rows>;
Trace load(const char *file, const Config &c) {
  std::ifstream in(file);
  std::string s;
  std::getline(in, s);
  Trace trace;
  while (std::getline(in, s)) {
    std::replace(s.begin(), s.end(), ',', ' ');
    std::istringstream fields(s);
    U step, layer, row;
    if (!(fields >> step >> layer >> row) || layer >= c.layers)
      throw std::invalid_argument("row");
    U index = step * c.layers + layer;
    if (index == trace.size())
      trace.emplace_back();
    if (index + 1 != trace.size() || row != trace.back().size())
      throw std::invalid_argument("order");
    std::vector<unsigned> ids;
    unsigned e;
    while (fields >> e)
      ids.push_back(e);
    if (!fields.eof() || ids.size() != c.k)
      throw std::invalid_argument("expert");
    trace.back().push_back(ids);
  }
  if (trace.empty() || trace.size() % c.layers)
    throw std::invalid_argument("incomplete");
  for (auto &r : trace)
    if (r.size() != trace.front().size())
      throw std::invalid_argument("batch");
  return trace;
}
#include <array>
#include <random>
Trace synthetic(const Config &c, U batch) {
  std::mt19937 rng(2312);
  Trace t(c.layers, Rows(batch));
  for (auto &layer : t)
    for (auto &row : layer) {
      while (row.size() < c.k) {
        unsigned v = rng() % c.experts;
        if (std::find(row.begin(), row.end(), v) == row.end())
          row.push_back(v);
      }
    }
  return t;
}
using Local = std::vector<std::array<U, 3>>;
Local local_times(const char *file) {
  std::ifstream input(file);
  Local l;
  U a, b, d;
  while (input >> a >> b >> d)
    l.push_back({a, b, d});
  if (!input.eof() || l.size() != 48)
    throw std::invalid_argument("GPU samples");
  return l;
}
void experiment(Config cfg, const Trace &trace, const Local &gpu,
                std::string mode, int placement, std::string model,
                U offset = 0, U attention = 0) {
  bool priv = mode == "private" || mode == "direct";
  bool single = mode == "whole";
  bool serial = mode == "serial", ping = mode == "ping";
  bool united = mode == "merge" || mode == "local_merge";
  bool adaptive = mode == "window";
  if (priv)
    cfg.stacks /= 2;
  if (mode == "direct" || mode == "local_merge" || mode == "local_fifo") {
    cfg.rtt = 500;
    cfg.link = 400000000000ULL;
  }
  Pool p(cfg), q(cfg);
  U idx[2] = {}, next[2] = {0, offset}, device = 0;
  U total = 0, reads = 0, ops = 0, bytes = 0, wire = 0, maxwait = 0, wait = 0,
    merges = 0, internal = 0;
  U n = trace.size();
  // Deterministic attention jitter. Arrival at the pool follows attention.
  auto before = [&](U i, int j) {
    return attention ? attention + ((i * 17 + j * 37) % 11) * 1000 : 0;
  };
  next[0] += before(0, 0);
  next[1] += before(0, 1);
  U last_reply[2] = {};
  U credit = cfg.rtt; // cold-start allowance for credit mode only
  while (idx[0] < n || idx[1] < n) {
    int a = (idx[0] == n || (idx[1] < n && next[1] < next[0]));
    int b = 1 - a;
    U i = idx[a], at = next[a];
    if (ping || serial)
      at = std::max(device, at);
    bool pair =
        single || united || (adaptive && idx[b] == i && next[b] <= at + 1000);
    // A fixed 1 us timer expires even if no matching request arrives.
    if (adaptive && !pair)
      at += 1000;
    auto key = [&](U j) { return Key{1, j / cfg.layers, j % cfg.layers}; };
    auto &layer = trace[i];
    auto mid = layer.begin() + layer.size() / 2;
    Rows x(layer.begin(), mid), y(mid, layer.end());
    // Both commands must already be present. Evaluate on copies of the
    // current queue state. Neither the next layer nor GPU duration is known.
    // A bounded rendezvous may spend only the saving observed on the previous
    // paired command. No token or expert identifiers from a future layer.
    bool credit_mode = mode == "credit" || mode == "phase";
    if (credit_mode) {
      U deadline = at + credit;
      if (idx[b] == i && next[b] <= deadline)
        at = next[b];
      else {
        at = deadline;
        credit = 0;
      }
    }
    if ((mode == "causal" || credit_mode) && idx[b] == i && next[b] == at) {
      Pool one = p, two = p;
      auto test = one.issue(at, layer, placement != 0, placement == 2);
      auto first = two.issue(at, a ? y : x, placement != 0, placement == 2);
      auto second = two.issue(at, a ? x : y, placement != 0, placement == 2);
      U limit = std::max(first.ready, second.ready);
      // The earlier reply can hide front-end work from the next layer.
      // Use the observed gap since the last reply; do not peek at next routes.
      U overlap = 0;
      if (mode == "phase" && i) {
        U gap = next[a] - last_reply[a];
        overlap = std::min(gap, limit - first.ready);
      }
      pair = test.ready + overlap < limit;
      credit = pair ? std::min<U>((limit - test.ready) / 2, cfg.rtt) : 0;
    }
    Rows batch;
    if (pair) {
      at = std::max(at, next[b]);
      batch = combine(key(i), x, key(idx[b]), y);
      ++merges;
    } else
      batch = a ? y : x;
    auto &pool = (priv && a) ? q : p;
    auto r = pool.issue(at, batch, placement != 0, placement == 2);
    total += r.unique;
    reads += r.scheduled;
    ops += r.ops;
    bytes += r.physical;
    wire += r.in + r.out;
    internal += r.internal;
    auto advance = [&](int j) {
      U local = gpu.empty() ? 0 : gpu[i % cfg.layers][single ? 2 : j];
      U done = (single ? at : next[j]) + local;
      if (ping || serial)
        done = at + local;
      U residual = hbfsim::arch::wait_ns(r.ready, done);
      wait += residual;
      maxwait = std::max(maxwait, residual);
      last_reply[j] = r.ready;
      next[j] = join(done, r.ready);
      if (serial)
        device = next[j];
      if (ping)
        device = done;
      ++idx[j];
      if (idx[j] < n)
        next[j] += before(idx[j], j);
    };
    advance(a);
    if (pair)
      advance(b);
  }
  std::cout << model << ',' << mode << ',' << placement << ',' << offset << ','
            << total << ',' << reads << ',' << ops << ',' << bytes << ','
            << wire << ',' << internal << ',' << next[0] << ',' << next[1]
            << ',' << wait << ',' << maxwait << ',' << merges << '\n';
}
// Give the private baseline the same ability to overlap: split each
// host's 48 requests into two streams of 24. A single non-preemptive GPU
// executes attention and local experts; a local pool runs concurrently.
void private_ping(Config cfg, const Trace &t) {
  cfg.stacks /= 2;
  cfg.link = 400000000000ULL;
  cfg.rtt = 500;
  U times[2] = {}, jobs = 0, bytes = 0, wire = 0, ops = 0, internal = 0;
  for (int h = 0; h < 2; ++h) {
    Pool pool(cfg);
    U idx[2] = {}, next[2] = {}, device = 0;
    while (idx[0] < t.size() || idx[1] < t.size()) {
      int j = idx[0] == t.size() || (idx[1] < t.size() && next[1] < next[0]);
      U i = idx[j]++;
      auto start = t[i].begin() + 48 * h + 24 * j;
      U at = std::max(device, next[j]) +
             (95000 + ((i * 17 + h * 37) % 11) * 1000) / 2;
      auto r = pool.issue(at, Rows(start, start + 24), true, false);
      device = at + 60000;
      next[j] = join(device, r.ready);
      jobs += r.scheduled;
      bytes += r.physical;
      wire += r.in + r.out;
      ops += r.ops;
      internal += r.internal;
    }
    times[h] = std::max(next[0], next[1]);
  }
  std::cout << "k31-jitter" << cfg.stacks * 2 << ",private_ping,1,0," << jobs
            << ',' << jobs << ',' << ops << ',' << bytes << ',' << wire << ','
            << internal << ',' << times[0] << ',' << times[1] << ",,,0\n";
}
// Two clients with independent GPU state. One returns from a tool call,
// the other decodes four steps. Only issue a layer once its previous
// result is back. Each prefill chunk goes through every layer in order.
void mixed(Config c) {
  const U prompt = 886, active = 48, steps = 4;
  auto routes = synthetic(c, prompt + active * steps);
  std::ofstream out("mixed.csv");
  out.exceptions(std::ios::failbit);
  out << "chunk,step0_ns,step1_ns,step2_ns,step3_ns,prefill_end_ns,decode_"
         "bytes,prefill_bytes,decode_ops,prefill_ops,wire,max_decode_layer_"
         "ns\n";
  for (U chunk : {0, 886, 32, 96, 64, 1}) {
    U width = chunk;
    Pool pool(c);
    U dl = 0, pl = 0, offset = chunk ? 0 : prompt;
    U d = 0, p = 0, db = 0, pb = 0, dc = 0, pc = 0, wire = 0, peak = 0,
      previous = 0;
    out << chunk;
    while (dl < steps * c.layers || offset < prompt) {
      if (offset < prompt && (dl == steps * c.layers || p <= d)) {
        // Mode 1 uses the decoder's observed end notification. Do not
        // widen a chunk mid-layer or act before the final reply.
        if (chunk == 1 && pl == 0)
          width = (dl == steps * c.layers && p >= d) ? prompt : 32;
        const U count = std::min(width, prompt - offset);
        auto start = routes[pl].begin() + offset;
        auto r = pool.issue(p, Rows(start, start + count), true, false);
        p = r.ready;
        pb += r.physical;
        pc += r.ops;
        wire += r.in + r.out;
        if (++pl == c.layers) {
          pl = 0;
          offset += count;
        }
      } else {
        auto start =
            routes[dl % c.layers].begin() + prompt + active * (dl / c.layers);
        auto r = pool.issue(d, Rows(start, start + active), true, false);
        peak = std::max(peak, r.ready - d);
        d = r.ready;
        db += r.physical;
        dc += r.ops;
        wire += r.in + r.out;
        if (++dl % c.layers == 0) {
          out << ',' << (d - previous);
          previous = d;
        }
      }
    }
    out << ',' << p << ',' << db << ',' << pb << ',' << dc << ',' << pc << ','
        << wire << ',' << peak << '\n';
  }
}

int main(int argc, char **argv) try {
  if (argc != 3)
    return 2;
  Config c;
  auto trace = load(argv[1], c);
  auto gpu = local_times(argv[2]);
  if (trace.front().size() != 16)
    throw std::invalid_argument("expected B16");
  std::ofstream times("pool_ns.txt"), weights("weight_ns.txt"),
      layers("layers.csv");
  times.exceptions(std::ios::failbit);
  weights.exceptions(std::ios::failbit);
  layers.exceptions(std::ios::failbit);
  layers << "layer,unique,jobs,bytes,ops,rx,tx,internal,service_ns,weight_link_"
            "ns\n";
  Pool p(c);
  U t = 0;
  for (U i = 0; i < c.layers; ++i) {
    auto r = p.issue(t, trace[i], true);
    U link = ns(r.unique * c.weight(), c.link) + c.rtt;
    times << r.ready - t << "\n";
    weights << link << "\n";
    layers << i << ',' << r.unique << ',' << r.scheduled << ',' << r.physical
           << ',' << r.ops << ',' << r.in << ',' << r.out << ',' << r.internal
           << ',' << r.ready - t << ',' << link << '\n';
    t = r.ready;
  }
  std::cout << "model,mode,placement,offset_ns,unique,jobs,ops,bytes,wire,"
               "internal,a_ns,b_ns,wait_ns,maxwait_ns,merged\n";
  auto run = [](Config c, const Trace &t, const Local &l, std::string model) {
    for (int placement : {0, 1, 2}) {
      for (auto m : {"direct", "private", "fifo", "merge", "window", "causal",
                     "local_fifo", "local_merge", "whole", "serial", "ping"})
        experiment(c, t, l, m, placement, model);
    }
    experiment(c, t, l, "window", 2, model, 20000);
  };
  run(c, trace, {}, "qwen-service");
  trace.resize(c.layers);
  run(c, trace, gpu, "qwen-local");
  experiment(c, trace, gpu, "phase", 1, "qwen-local");
  c.hidden = 3584;
  c.k = 16;
  c.experts = 896;
  c.width = 1792;
  c.layers = 92;
  c.stacks = 32;
  c.groups = 4;
  auto small = synthetic(c, 96);
  run(c, small, {}, "k31-proxy96");
  // Minimum width for two 48-token clients rather than one 96-token client.
  c.width = 1536;
  run(c, small, {}, "k31-host48");
  experiment(c, small, {}, "phase", 1, "k31-host48");
  Local local(c.layers, {120000, 120000, 240000});
  for (auto m : {"direct", "local_merge", "local_fifo", "merge", "fifo",
                 "causal", "credit", "phase"})
    experiment(c, small, local, m, 1, "k31-jitter", 0, 95000);
  // A smaller shared box versus private devices with equal total stacks.
  private_ping(c, small);
  c.stacks = 24;
  mixed(c);
  private_ping(c, small);
  for (auto m : {"direct", "local_fifo", "fifo", "merge", "causal"})
    experiment(c, small, local, m, 1, "k31-jitter24", 0, 95000);
  experiment(c, small, local, "phase", 1, "k31-jitter24", 0, 95000);
  Config power = c;
  power.limit_power(1200, 8500);
  for (auto m : {"direct", "fifo", "merge", "phase"})
    experiment(power, small, local, m, 1, "k31-power24", 0, 95000);
  c.stacks = 32;
  Config low = c;
  low.ops = 1500000000000ULL;
  experiment(low, small, {}, "merge", 1, "k31-lowmac");
  c.stacks = 28;
  experiment(c, small, {}, "merge", 1, "k31-host48-28");
  experiment(c, small, {}, "causal", 1, "k31-host48-28");
  experiment(c, small, local, "credit", 1, "k31-jitter28", 0, 95000);
  experiment(c, small, local, "phase", 1, "k31-jitter28", 0, 95000);
  c.groups = 7;
  experiment(c, small, local, "fifo", 1, "k31-jitter28-g7", 0, 95000);
  experiment(c, small, local, "credit", 1, "k31-jitter28-g7", 0, 95000);
  experiment(c, small, local, "direct", 1, "k31-jitter28", 0, 95000);
  c.groups = 4;
  c.stacks = 32;
  c.tr = 15000;
  c.planes = 512;
  c.page = 16384;
  experiment(c, small, {}, "merge", 1, "k31-host48-slow");
  experiment(c, small, {}, "direct", 1, "k31-host48-slow");
  c.tr = 4000;
  c.planes = 2048;
  c.page = 4096;
  c.width = 2688;
  c.groups = 8;
  auto large = synthetic(c, 256);
  run(c, large, {}, "k31-proxy256");
  c.sram *= 2;
  experiment(c, large, {}, "merge", 1, "k31-proxy256-8MiB");
  c.width = 1920;
  c.groups = 4;
  experiment(c, large, {}, "merge", 1, "k31-host128-8MiB");
  experiment(c, large, {}, "fifo", 1, "k31-host128-8MiB");
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
