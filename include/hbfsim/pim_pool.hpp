#pragma once
#include <algorithm>
#include <hbfsim/arch_pool.hpp>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace hbfsim::pim {
using U = std::uint64_t;
using Rows = std::vector<std::vector<unsigned>>;
inline U ceil_div(U x, U d) {
  if (!d)
    throw std::invalid_argument("zero denominator");
  return x / d + (x % d != 0);
}
inline U ns(U x, U rate) {
  if (!rate)
    throw std::invalid_argument("zero rate");
  auto t = (__uint128_t(x) * 1000000000 + rate - 1) / rate;
  if (t > UINT64_MAX)
    throw std::overflow_error("duration");
  return U(t);
}
inline U join(U gpu, U reply) {
  return arch::sat_add(gpu, arch::wait_ns(reply, gpu));
}
struct Key {
  U version, step, layer;
  bool operator==(const Key &) const = default;
};
inline Rows combine(Key a, const Rows &x, Key b, const Rows &y) {
  if (a != b)
    throw std::invalid_argument("incompatible commands");
  Rows z = x;
  z.insert(z.end(), y.begin(), y.end());
  return z;
}
struct Config {
  U hidden = 2048, width = 384, k = 8, experts = 128, layers = 48, stacks = 8;
  U groups = 1; // EP groups; replicas inside each group
  U page = 4096, planes = 2048, tr = 4000, bw = 1152000000000ULL,
    ops = 12288000000000ULL;
  U link = 85000000000ULL, rtt = 10000, fabric = 2000000000000ULL;
  U sram = 4194304, accum = 16777216, capacity = 256000000000ULL;
  // Apply once to the whole installation before splitting private pools.
  // 200 W controller allowance plus 4.5 W logic per stack. Static envelope,
  // not a thermal transient or a temperature prediction.
  void limit_power(U watts, U femtojoules_per_bit) {
    if (!stacks || stacks > 4096 || watts > 1000000 || !femtojoules_per_bit ||
        femtojoules_per_bit > 1000000 || 2 * watts <= 400 + 9 * stacks)
      throw std::invalid_argument("invalid read power budget");
    auto bytes = __uint128_t(2 * watts - 400 - 9 * stacks) *
                 1000000000000000ULL / (16 * stacks * femtojoules_per_bit);
    bw = static_cast<U>(std::min<__uint128_t>(bw, bytes));
  }
  U bandwidth() const {
    return static_cast<U>(std::min<__uint128_t>(bw, __uint128_t(planes) * page *
                                                        1000000000ULL / tr));
  }
  U route_bytes = 4, result_bytes = 2;
  U weight_block_bytes = 17; // 32 weights, W4+scale or 64 bytes BF16
  U weight() const { return 3 * hidden * width * weight_block_bytes / 32; }
};
struct Receipt {
  U ready = 0, start = 0, finish = 0, read = 0, ops = 0, in = 0, out = 0,
    internal = 0;
  U busy = 0, unique = 0, tiles = 0, physical = 0, scheduled = 0;
};
// A command belongs to exactly one (version, step, layer). Within a tile,
// weights stream through the MACs. Stack tails are independent across commands.
// The controller broadcasts one input per routed slot and reduces FP32
// partials. This is a service model, not a NAND page or instruction trace.
class Pool {
  Config c;
  std::vector<U> tails;
  U ingress = 0, egress = 0, fanout = 0, reduce = 0;
  static U book(U &tail, U at, U duration) {
    return tail = arch::tail_step(tail, at, duration).end;
  }

public:
  explicit Pool(Config cfg) : c(cfg) {
    if ((c.weight_block_bytes != 17 && c.weight_block_bytes != 64) ||
        !c.groups || c.stacks % c.groups || !c.stacks || c.stacks > 4096 ||
        !c.hidden || !c.width || c.width % 128 || !c.k || c.k > c.experts ||
        !c.layers || !c.page || !c.planes || !c.tr || !c.bandwidth() ||
        !c.ops || !c.link || !c.fabric)
      throw std::invalid_argument("invalid geometry");
    tails.resize(c.stacks);
  }
  Receipt issue(U at, const Rows &rows, bool replicate, bool split = true) {
    if (rows.empty())
      throw std::invalid_argument("empty request");
    U resident = ceil_div(c.experts, replicate ? c.groups : c.stacks);
    U page_bytes = ceil_div(c.weight(), c.page) * c.page;
    if (__uint128_t(resident) * page_bytes * c.layers > c.capacity)
      throw std::invalid_argument("replicas exceed capacity");
    // Bound simultaneous input and gate/up scratch, plus controller output.
    U limit = std::min(c.sram / (c.hidden * 2 + 2 * c.width * 4),
                       c.accum / (4 * c.hidden));
    if (!limit)
      throw std::invalid_argument("scratch too small");
    for (auto &row : rows) {
      std::vector<bool> seen(c.experts);
      if (row.size() != c.k)
        throw std::invalid_argument("top k");
      for (auto e : row) {
        if (e >= c.experts || seen[e])
          throw std::invalid_argument("bad route");
        seen[e] = true;
      }
    }
    Receipt r;
    r.in = rows.size() * (2 * c.hidden + c.route_bytes * c.k);
    r.out = rows.size() * c.result_bytes * c.hidden;
    U ready = book(ingress, at, ns(r.in, c.link)) + c.rtt / 2;
    r.start = UINT64_MAX;
    for (U lo = 0; lo < rows.size(); lo += limit) {
      U hi = std::min<U>(rows.size(), lo + limit);
      ++r.tiles;
      std::vector<U> counts(c.experts);
      for (U i = lo; i < hi; ++i)
        for (auto e : rows[i])
          ++counts[e];
      U slots = (hi - lo) * c.k;
      U begin = book(fanout, ready, ns(slots * c.hidden * 2, c.fabric));
      r.internal += slots * c.hidden * 6;
      U read_time = ns(page_bytes, c.bandwidth());
      U single = 6 * c.hidden * c.width;
      r.ops += single * slots;
      struct Job {
        U expert, cost;
      };
      std::vector<Job> jobs;
      for (U e = 0; e < c.experts; ++e)
        if (U n = counts[e]) {
          ++r.unique;
          U chunk = static_cast<U>(std::min<__uint128_t>(
              n, 1 + (__uint128_t(read_time) * c.ops - 1) /
                         (1000000000ULL * single)));
          U parts = replicate && split
                        ? std::min(c.stacks / c.groups, ceil_div(n, chunk))
                        : 1;
          for (U j = 0; j < parts; ++j) {
            U tokens = n / parts + (j < n % parts);
            jobs.push_back(
                {e, std::max(read_time, ns(tokens * single, c.ops))});
          }
        }
      r.scheduled += jobs.size();
      r.read += jobs.size() * c.weight();
      r.physical += jobs.size() * page_bytes;
      std::stable_sort(jobs.begin(), jobs.end(),
                       [](auto a, auto b) { return a.cost > b.cost; });
      std::vector<U> load(c.stacks);
      for (auto j : jobs) {
        U s = j.expert % c.stacks;
        if (replicate) {
          auto end = [&](U i) { return std::max(tails[i], begin) + load[i]; };
          for (U i = j.expert % c.groups; i < c.stacks; i += c.groups)
            if (end(i) < end(s))
              s = i;
        }
        load[s] += j.cost;
      }
      U last = 0;
      for (U i = 0; i < c.stacks; ++i)
        if (load[i]) {
          // One pipeline fill per participating stack and tile.
          auto t = arch::tail_step(tails[i], begin, c.tr + load[i]);
          r.start = std::min(r.start, t.start);
          r.busy = std::max(r.busy, load[i]);
          last = std::max(last, tails[i] = t.end);
        }
      r.finish = last;
      ready = book(reduce, last, ns(slots * c.hidden * 4, c.fabric));
    }
    r.ready = book(egress, ready, ns(r.out, c.link)) + c.rtt - c.rtt / 2;
    return r;
  }
};
} // namespace hbfsim::pim
