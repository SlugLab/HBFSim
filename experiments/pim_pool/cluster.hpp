#pragma once
// Several GPU hosts in front of one shared Pool, or in front of one board per
// host. Hosts batch their own requests. Every layer runs attention on the host
// GPU, then sends one expert command while the GPU computes its own half.
#include "fast_pool.hpp"
#include <array>
#include <charconv>
#include <cmath>
#include <hbfsim/pim_pool.hpp>
#include <istream>
#include <map>
#include <queue>
#include <string>
#include <tuple>

namespace hbfsim::pim::cluster {
inline void need(bool ok, const char *what) {
  if (!ok)
    throw std::invalid_argument(what);
}
inline U mix(U x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

// GPU time of one layer against the batch size. Linear between measured
// batches, constant below the smallest one, no extrapolation above.
enum class Work { attention, half, full };
class Timing {
  std::map<U, std::array<U, 3>> t;

public:
  void add(U batch, U attention, U half, U full) {
    need(batch && t.emplace(batch, std::array<U, 3>{attention, half, full})
                      .second,
         "duplicate or empty batch");
  }
  U largest() const { return t.empty() ? 0 : t.rbegin()->first; }
  U get(U batch, Work w) const {
    auto hi = t.lower_bound(batch);
    need(hi != t.end(), "batch beyond the timing table");
    auto i = size_t(w);
    if (hi->first == batch || hi == t.begin())
      return hi->second[i];
    auto lo = std::prev(hi);
    double f = double(batch - lo->first) / double(hi->first - lo->first);
    return U(double(lo->second[i]) * (1 - f) + double(hi->second[i]) * f + .5);
  }
};

// Recorded router output. A token keeps its experts of all layers together,
// and a request walks the recorded steps of one sequence.
class Routes {
  U layers, experts, k;
  std::map<std::pair<U, U>, std::vector<std::vector<unsigned>>> raw;
  // token, layer, k. Contiguous because a token is read layer after layer.
  std::vector<std::uint16_t> flat;
  U count = 0;
  const std::uint16_t *at(U token, U layer) const {
    return flat.data() + (token * layers + layer) * k;
  }
  std::map<U, std::vector<U>> steps;                      // tokens of a step

public:
  Routes(U layers_, U experts_, U k_) : layers(layers_), experts(experts_), k(k_) {
    need(layers && k && k <= experts && experts <= 65536, "route geometry");
  }
  void add(U step, U layer, U row, std::vector<unsigned> e) {
    need(layer < layers && e.size() == k, "route shape");
    for (size_t i = 0; i < k; ++i)
      need(e[i] < experts && std::find(e.begin(), e.begin() + long(i), e[i]) ==
                                 e.begin() + long(i),
           "expert id");
    auto &t = raw[{row, step}];
    t.resize(layers);
    need(t[layer].empty(), "duplicate route");
    t[layer] = std::move(e);
  }
  void finish() {
    need(!raw.empty(), "no routes");
    for (auto &[key, t] : raw) {
      for (auto &e : t) {
        need(!e.empty(), "token without a route in some layer");
        flat.insert(flat.end(), e.begin(), e.end());
      }
      steps[key.second].push_back(count++);
    }
    raw.clear();
  }
  U size() const { return count; }
  U depth() const { return layers; }
  U token(U request, U step) const {
    return (mix(request) % size() + step) % size();
  }
  const std::uint16_t *get(U token, U layer) const { return at(token, layer); }
  // Mean distinct experts per layer for a batch drawn as the simulator draws
  // it, and for a batch taken from one recorded step (0 if none is as large).
  std::pair<double, double> overlap(U batch, U trials) const {
    need(batch && trials, "overlap");
    double drawn = 0, recorded = 0;
    U found = 0;
    auto distinct = [&](const std::vector<U> &pick, U layer) {
      std::vector<bool> seen(experts);
      U n = 0;
      for (U t : pick)
        for (U i = 0; i < k; ++i)
          if (auto e = at(t, layer)[i]; !seen[e])
            seen[e] = true, ++n;
      return double(n);
    };
    U seed = 0;
    for (U i = 0; i < trials; ++i) {
      std::vector<U> a, b;
      for (U j = 0; j < batch; ++j)
{
        U request = mix(++seed);
        a.push_back(token(request, mix(++seed) % 512));
      }
      std::vector<const std::vector<U> *> wide;
      for (auto &s : steps)
        if (s.second.size() >= batch)
          wide.push_back(&s.second);
      if (!wide.empty()) {
        b = *wide[mix(++seed) % wide.size()];
        for (U j = 0; j < batch; ++j)
          std::swap(b[j], b[j + mix(++seed) % (b.size() - j)]);
        b.resize(batch);
        ++found;
      }
      for (U l = 0; l < layers; ++l) {
        drawn += distinct(a, l);
        recorded += distinct(b, l);
      }
    }
    return {drawn / double(trials * layers),
            found ? recorded / double(found * layers) : 0};
  }
};

struct Request {
  U at = 0, output = 0; // us, tokens
  long parent = -1;     // earlier request that holds the longest prefix
};

// CSV with an exact header and integer cells.
inline std::vector<std::vector<long long>> table(std::istream &in,
                                                 const std::string &header) {
  std::string s;
  need(bool(std::getline(in, s)) && s == header, "unexpected CSV header");
  size_t width = size_t(std::count(header.begin(), header.end(), ',')) + 1;
  std::vector<std::vector<long long>> out;
  while (std::getline(in, s)) {
    std::vector<long long> r;
    const char *p = s.data(), *end = p + s.size();
    while (true) {
      long long v = 0;
      auto [q, e] = std::from_chars(p, end, v);
      need(e == std::errc() && (q == end || *q == ','), "bad CSV cell");
      r.push_back(v);
      if (q == end)
        break;
      p = q + 1;
    }
    need(r.size() == width, "bad CSV row length");
    out.push_back(std::move(r));
  }
  need(!out.empty(), "empty CSV");
  return out;
}
inline Routes read_routes(std::istream &in, U layers, U experts, U k) {
  std::string header = "step,layer,row";
  for (U i = 0; i < k; ++i)
    header += ",e" + std::to_string(i);
  Routes out(layers, experts, k);
  for (auto &r : table(in, header)) {
    for (auto v : r)
      need(v >= 0 && v < (1LL << 31), "negative or huge route field");
    out.add(U(r[0]), U(r[1]), U(r[2]), {r.begin() + 3, r.end()});
  }
  out.finish();
  return out;
}
inline Timing read_timing(std::istream &in) {
  Timing out;
  for (auto &r : table(in, "batch,attn_ns,half_ns,full_ns")) {
    for (auto v : r)
      need(v >= 0, "negative time");
    out.add(U(r[0]), U(r[1]), U(r[2]), U(r[3]));
  }
  return out;
}
inline std::vector<Request> read_requests(std::istream &in) {
  std::vector<Request> out;
  for (auto &r : table(in, "arrival_us,input,output,parent")) {
    need(r[0] >= 0 && r[1] >= 0 && r[2] > 0, "bad request");
    need(out.empty() || out.back().at <= U(r[0]), "requests out of order");
    need(r[3] >= -1 && r[3] < (long long)(out.size()), "bad parent");
    out.push_back({U(r[0]), U(r[2]), long(r[3])});
  }
  return out;
}

// gpu: whole experts on the host GPU. ideal: the pool answers at once.
// pool: all hosts share one Pool. own: one board for every "share" hosts.
enum class Mode { gpu, ideal, pool, own };
// trace: recorded arrivals. same: every host replays the same requests at the
// same time. shift: the same requests, rotated by span/hosts per host.
enum class Shape { trace, same, shift };
struct Options {
  Mode mode = Mode::pool;
  Shape shape = Shape::trace;
  U hosts = 1, cohorts = 1, share = 1;
  U cap = 128; // active requests per host
  bool sticky = false, split = true;
  U spill = 0; // sticky: leave a home this many requests above the least loaded
  U parts = 1; // most parts of a batch that overlap attention and board
  bool cables = false; // a link of its own for every host of a box
  double rate = 1, jitter = 0; // arrival speedup, +- attention time
  U skip = 0, period = 0;      // us in the trace, period 0 does not wrap
  U span = 0, warm = 0;        // simulated ns
  U constant = 0, steps = 0;   // fixed batch per host, steps per cohort
  Config pool;                 // stacks: total for pool, per board for own
  U own_link = 400000000000ULL, own_rtt = 500;
};
struct Result {
  std::vector<std::pair<U, U>> intervals; // ns, tokens
  U tokens = 0, bytes = 0, ops = 0, wire = 0, unique = 0, commands = 0;
  U late = 0, stacks = 0, window = 0;
  U arrived = 0, finished = 0, running = 0, waiting = 0;
  U offered = 0, queued = 0, worst_wait = 0, peak = 0;
  double active = 0, busiest = 0;
  // Nearest rank over tokens.
  U percentile(double p) const {
    if (!tokens)
      throw std::runtime_error("no tokens in the window");
    U rank = std::max<U>(1, U(std::ceil(p * double(tokens) - 1e-9))), seen = 0;
    for (auto [t, n] : intervals)
      if ((seen += n) >= rank)
        return t;
    return intervals.back().first;
  }
};

// The board as a multiple of 1/unit stack, by default 1/8. Bandwidth, planes, operations and
// capacity shrink together, latency and controller SRAM do not. With small
// unset the smallest whole number of equal stacks carries the total, so eight
// eighths are exactly one stack. With small set each eighth is its own device.
// gang keeps the stack count a multiple, for weights that span several stacks.
inline Config fraction(Config c, U parts, bool small, U gang = 1, U unit = 8) {
  need(parts && gang && unit && (!small || gang == 1), "board size");
  c.stacks = small ? parts : gang * ceil_div(parts, unit * gang);
  U num = small ? 1 : parts, den = small ? unit : unit * c.stacks;
  c.bw = c.bw * num / den;
  c.planes = c.planes * num / den;
  c.ops = c.ops * num / den;
  c.capacity = c.capacity * num / den;
  return c;
}
// As many copies of the weights as the stacks hold, at least one.
inline Config copies(Config c) {
  U page_bytes = ceil_div(c.weight(), c.page) * c.page;
  for (U g = 1; g <= c.stacks; ++g)
    if (c.stacks % g == 0 &&
        __uint128_t(ceil_div(c.experts, g)) * page_bytes * c.layers <=
            c.capacity) {
      c.groups = g;
      return c;
    }
  throw std::invalid_argument("weights do not fit");
}

inline Result run(const Options &o, const Routes &routes, const Timing &timing,
                  const std::vector<Request> &trace) {
  const U layers = o.pool.layers;
  need(o.hosts && o.cohorts && o.share && o.hosts % o.share == 0, "hosts");
  need(o.parts && (o.parts == 1 || o.cohorts == 1), "parts");
  need(o.rate > 0 && o.jitter >= 0 && o.jitter < 1, "rate or jitter");
  need(routes.depth() == layers, "routes and pool differ in layers");
  const U cap = (o.constant ? o.constant : o.cap) / o.cohorts;
  need(cap && cap <= timing.largest(), "batch cap beyond the timing table");
  if (o.constant)
    need(o.constant % o.cohorts == 0 && (o.steps || o.span), "constant load");
  else
    need(!trace.empty() && o.span > o.warm && !o.steps, "load");
  const U span = o.span ? o.span : UINT64_MAX;

  Result out;
  Config c = o.pool;
  std::vector<FastPool> pools;
  const U sharing = o.mode == Mode::own ? o.share : o.hosts;
  const U ports = o.cables ? sharing : 1;
  if (o.mode == Mode::pool)
    pools.assign(1, FastPool(c, ports));
  if (o.mode == Mode::own) {
    c.link = o.own_link;
    c.rtt = o.own_rtt;
    pools.assign(o.hosts / o.share, FastPool(c, ports));
  }
  out.stacks = c.stacks * pools.size();

  struct Active {
    U id, left, step, at;
  };
  struct Cohort {
    std::vector<Active> run;
    std::vector<Active> wait;
    U layer = 0, begin = 0, steps = 0;
    U part = 0;            // the part whose attention or command is next
    std::vector<U> reply{0}; // of the latest layer, one per part
    bool busy = false;
  };
  struct Host {
    std::vector<Cohort> c;
    U gpu = 0, load = 0, tokens = 0;
  };
  std::vector<Host> hosts(o.hosts);
  for (auto &h : hosts)
    h.c.resize(o.cohorts);

  struct Arrival {
    U at, id, output;
    long host; // -1: least loaded at arrival
  };
  std::vector<Arrival> arrivals;
  std::vector<U> home(trace.size());
  U roots = 0;
  need(!o.period || trace.empty() || trace.back().at < o.period,
       "trace longer than its period");
  for (U i = 0; i < trace.size() && !o.constant; ++i) {
    auto &r = trace[i];
    home[i] = r.parent < 0 ? roots++ % o.hosts : home[size_t(r.parent)];
    if (!o.period && r.at < o.skip)
      continue;
    U late = o.period ? (r.at + o.period - o.skip % o.period) % o.period
                      : r.at - o.skip;
    double at = double(late) * 1000 / o.rate;
    if (at >= double(span))
      continue;
    if (o.shape == Shape::trace)
      arrivals.push_back({U(at), i, r.output, o.sticky ? long(home[i]) : -1});
    else if (i % o.hosts == 0)
      for (U h = 0; h < o.hosts; ++h)
        arrivals.push_back(
            {o.shape == Shape::same ? U(at) : (U(at) + h * (span / o.hosts)) % span,
             i + h, r.output, long(h)});
  }
  std::stable_sort(arrivals.begin(), arrivals.end(),
                   [](auto &a, auto &b) { return a.at < b.at; });

  enum Kind { arrive, attention, expert };
  struct Event {
    U at, seq;
    Kind kind;
    U a, b;
    bool operator>(const Event &e) const {
      return std::tie(at, seq) > std::tie(e.at, e.seq);
    }
  };
  std::priority_queue<Event, std::vector<Event>, std::greater<>> q;
  U seq = 0;
  for (U i = 0; i < arrivals.size(); ++i)
    q.push({arrivals[i].at, seq++, arrive, i, 0});
  std::vector<const std::uint16_t *> rows;
  // Tokens [n * p / parts, n * (p + 1) / parts) of a batch in one layer.
  auto load = [&](const Cohort &k, U p, U parts, U layer) {
    const U n = k.run.size();
    rows.clear();
    for (U i = n * p / parts; i < n * (p + 1) / parts; ++i)
      rows.push_back(
          routes.get(routes.token(k.run[i].id, k.run[i].step), layer));
  };
  // Predicted time of one layer with the batch cut into so many parts: the
  // first layer played twice on an idle box, second period taken.
  std::vector<FastPool> idle;
  if (o.parts > 1 && !pools.empty())
    idle.push_back(pools[0]);
  U clock = 0;
  auto period = [&](const Cohort &k, U parts) {
    std::vector<U> reply(parts, clock);
    U gpu = clock, begin = clock;
    for (U turn = 0; turn < 2; ++turn) {
      begin = gpu = std::max(gpu, reply[0]);
      for (U p = 0; p < parts; ++p) {
        load(k, p, parts, 0);
        gpu = std::max(gpu, reply[p]) +
              timing.get(rows.size(), Work::attention);
        reply[p] = idle[0].issue(gpu, rows, o.split).ready;
      }
      gpu += timing.get(k.run.size(), Work::half);
    }
    const U out = std::max(gpu, reply[0]) - begin;
    clock = std::max(gpu, *std::max_element(reply.begin(), reply.end()));
    return out;
  };
  auto start = [&](U i, U j, U now) {
    auto &k = hosts[i].c[j];
    size_t n = std::min<size_t>(k.wait.size(), cap - k.run.size());
    for (size_t x = 0; x < n; ++x)
      if (k.wait[x].step) { // passed over at an earlier boundary
        k.wait[x].step = 0;
        out.worst_wait = std::max(out.worst_wait, now - k.wait[x].at);
      }
    k.run.insert(k.run.end(), k.wait.begin(), k.wait.begin() + long(n));
    k.wait.erase(k.wait.begin(), k.wait.begin() + long(n));
    for (auto &w : k.wait) {
      out.queued += !w.step;
      w.step = 1;
    }
    k.busy = !k.run.empty() && (!o.steps || k.steps < o.steps);
    k.layer = 0;
    k.begin = now;
    if (!k.busy)
      return;
    U parts = 1;
    if (!idle.empty())
      for (U p = 2, best = period(k, 1);
           p <= std::min<U>(o.parts, k.run.size()); ++p)
        if (U t = period(k, p); t < best)
          best = t, parts = p;
    k.part = 0;
    k.reply.assign(parts, now);
    q.push({now, seq++, attention, i, j});
  };
  if (o.constant)
    for (U i = 0; i < o.hosts; ++i)
      for (U j = 0; j < o.cohorts; ++j) {
        for (U b = 0; b < cap; ++b)
          hosts[i].c[j].run.push_back(
              {(i * o.cohorts + j) * cap + b, UINT64_MAX, 0, 0});
        start(i, j, 0);
      }

  U end = 0;
  double occupied = 0;
  while (!q.empty() && q.top().at < span) {
    const Event e = q.top();
    q.pop();
    if (e.kind == arrive) {
      auto &r = arrivals[e.a];
      U best = 0;
      for (U i = 1; i < o.hosts; ++i)
        if (hosts[i].load < hosts[best].load)
          best = i;
      if (r.host >= 0 &&
          (!o.spill || hosts[size_t(r.host)].load < hosts[best].load + o.spill))
        best = U(r.host);
      auto &h = hosts[best];
      out.peak = std::max(out.peak, ++h.load);
      ++out.arrived;
      out.offered += r.output;
      auto held = [&](U j) { return h.c[j].run.size() + h.c[j].wait.size(); };
      U j = 0;
      for (U n = 1; n < o.cohorts; ++n)
        if (held(n) < held(j))
          j = n;
      h.c[j].wait.push_back({r.id, r.output, 0, e.at});
      if (!h.c[j].busy)
        start(best, j, e.at);
      continue;
    }
    auto &h = hosts[e.a];
    auto &k = h.c[e.b];
    const U b = k.run.size(), parts = k.reply.size();
    if (e.kind == attention) {
      U t = timing.get(b * (k.part + 1) / parts - b * k.part / parts,
                       Work::attention);
      if (o.jitter > 0) {
        U x = mix(mix(mix(e.a * o.cohorts + e.b) + k.steps) + k.layer +
                  (k.part << 32));
        t = U(double(t) * (1 + o.jitter * (2 * double(x >> 11) / 0x1p53 - 1)));
      }
      h.gpu = std::max(h.gpu, e.at) + t;
      q.push({h.gpu, seq++, expert, e.a, e.b});
      continue;
    }
    // The command leaves at the moment attention ends.
    U &reply = k.reply[k.part];
    reply = e.at;
    if (!pools.empty()) {
      load(k, k.part, parts, k.layer);
      auto r = pools[e.a / sharing].issue(e.at, rows, o.split,
                                          o.cables ? e.a % sharing : 0);
      reply = r.ready;
      if (e.at >= o.warm) {
        out.bytes += r.physical;
        out.ops += r.ops;
        out.wire += r.in + r.out;
        out.unique += r.unique;
        ++out.commands;
      }
    }
    // The next part starts when its own previous layer is complete.
    if (++k.part < parts) {
      q.push({std::max(e.at, k.reply[k.part]), seq++, attention, e.a, e.b});
      continue;
    }
    k.part = 0;
    h.gpu = std::max(h.gpu, e.at) +
            timing.get(b, o.mode == Mode::gpu ? Work::full : Work::half);
    if (e.at >= o.warm)
      for (U t : k.reply)
        out.late += t > h.gpu;
    if (++k.layer < layers) {
      q.push({std::max(h.gpu, k.reply[0]), seq++, attention, e.a, e.b});
      continue;
    }
    const U next =
        std::max(h.gpu, *std::max_element(k.reply.begin(), k.reply.end()));
    if (k.begin >= o.warm && next <= span) {
      out.intervals.push_back({next - k.begin, b});
      out.tokens += b;
      h.tokens += b;
      occupied += double(b) * double(next - k.begin);
      end = std::max(end, next);
    }
    ++k.steps;
    if (next <= span) {
      std::vector<Active> keep;
      for (auto a : k.run)
        if (++a.step < a.left)
          keep.push_back(a);
        else {
          --h.load;
          ++out.finished;
        }
      k.run = std::move(keep);
    }
    start(e.a, e.b, next);
  }
  U most = 0;
  for (auto &h : hosts) {
    most = std::max(most, h.tokens);
    for (auto &k : h.c)
      if (!o.constant) {
        out.running += k.run.size();
        out.waiting += k.wait.size();
      }
  }
  out.window = (o.span ? o.span : end) - o.warm;
  if (out.tokens) {
    out.active = occupied / double(out.window) / double(o.hosts);
    out.busiest = double(most) * double(o.hosts) / double(out.tokens);
  }
  std::sort(out.intervals.begin(), out.intervals.end());
  return out;
}
} // namespace hbfsim::pim::cluster
