#pragma once
// Pool::issue with replicate = true for the event loop: same arithmetic, no
// input checks and no allocation per command. pim_cluster_test compares both.
// Not filled in the receipt: start, read, internal, busy, scheduled.
#include <bit>
#include <hbfsim/pim_pool.hpp>
#include <utility>

namespace hbfsim::pim {
class FastPool {
  Config c;
  U limit, page_bytes, read_time, chunk, members, words;
  std::vector<unsigned> cost; // service time of a job against its tokens
  std::vector<U> tails, ingress, egress, first, routed;
  std::vector<unsigned> counts, ends;
  U fanout = 0, reduce = 0;
  struct Home {
    unsigned group, member;
  };
  std::vector<Home> homes;
  struct Job {
    unsigned expert, cost;
  };
  std::vector<Job> heavy, light;
  static U book(U &tail, U at, U duration) {
    return tail = std::max(tail, at) + duration;
  }
  // The stack that ends first, the home stack or else the lowest index on a
  // tie. ends holds, group by group, the end of every stack as an offset from
  // begin, narrow and contiguous so that the search compiles to vector code.
  // first marks the stacks that share the minimum. Every job costs time, so the
  // others keep it until all have been used.
  void place(const Job &j) {
    const auto [g, home] = homes[j.expert];
    unsigned *t = ends.data() + g * members;
    U *f = first.data() + g * words, w = 0;
    while (w < words && !f[w])
      ++w;
    if (w == words) { // the last stack at the old minimum has been used
      unsigned least = UINT32_MAX;
      for (U m = 0; m < members; ++m)
        least = std::min(least, t[m]);
      for (U m = 0; m < members; ++m)
        f[m / 64] |= U(t[m] == least) << m % 64;
      for (w = 0; !f[w];)
        ++w;
    }
    U s = home;
    if (!(f[s / 64] >> s % 64 & 1))
      s = 64 * w + U(std::countr_zero(f[w]));
    f[s / 64] &= ~(U(1) << s % 64);
    t[s] += j.cost;
  }
  // A closed loop keeps the backlog far below the 4 s that an offset can hold.
  U offset(U stack, U begin) const {
    const U wait = std::max(tails[stack], begin) - begin;
    if (wait >> 31)
      throw std::overflow_error("backlog");
    return wait;
  }

public:
  // ports: separate full-duplex links into the same box.
  explicit FastPool(Config cfg, U ports = 1) : c(cfg) {
    Pool check(cfg);
    limit = std::min(c.sram / (c.hidden * 2 + 2 * c.width * 4),
                     c.accum / (4 * c.hidden));
    page_bytes = ceil_div(c.weight(), c.page) * c.page;
    if (!limit || !ports || c.experts > 65536 ||
        __uint128_t(ceil_div(c.experts, c.groups)) * page_bytes * c.layers >
            c.capacity)
      throw std::invalid_argument("scratch, ports, experts or capacity");
    read_time = ns(page_bytes, c.bandwidth());
    const U single = 6 * c.hidden * c.width;
    chunk = U(
        std::min<__uint128_t>(limit, 1 + (__uint128_t(read_time) * c.ops - 1) /
                                             (1000000000ULL * single)));
    for (U n = 0; n <= limit; ++n)
      cost.push_back(unsigned(
          std::min<U>(1U << 30, std::max(read_time, ns(n * single, c.ops)))));
    if (cost.back() >> 30)
      throw std::invalid_argument("service time of one job");
    members = c.stacks / c.groups;
    tails.resize(c.stacks);
    ends.resize(c.stacks);
    counts.resize(c.experts);
    routed.resize(ceil_div(c.experts, 64));
    words = ceil_div(members, 64);
    first.resize(words * c.groups);
    for (U e = 0; e < c.experts; ++e)
      homes.push_back(
          {unsigned(e % c.groups), unsigned(e % c.stacks / c.groups)});
    ingress.resize(ports);
    egress.resize(ports);
  }
  // rows[i] points at the k distinct experts of token i.
  Receipt issue(U at, const std::vector<const std::uint16_t *> &rows,
                bool split, U port = 0) {
    Receipt r;
    const U tokens = rows.size();
    r.in = tokens * (2 * c.hidden + c.route_bytes * c.k);
    r.out = tokens * c.result_bytes * c.hidden;
    U ready = book(ingress[port], at, ns(r.in, c.link)) + c.rtt / 2;
    for (U lo = 0; lo < tokens; lo += limit) {
      const U hi = std::min(tokens, lo + limit), slots = (hi - lo) * c.k;
      ++r.tiles;
      for (U i = lo; i < hi; ++i)
        for (U j = 0; j < c.k; ++j)
          ++counts[rows[i][j]], routed[rows[i][j] / 64] |= U(1)
                                                           << rows[i][j] % 64;
      const U begin = book(fanout, ready, ns(slots * c.hidden * 2, c.fabric));
      r.ops += 6 * c.hidden * c.width * slots;
      heavy.clear();
      light.clear();
      for (unsigned word = 0; word < routed.size(); ++word)
        for (; routed[word]; routed[word] &= routed[word] - 1) {
          const unsigned e =
              64 * word + unsigned(std::countr_zero(routed[word]));
          const U n = std::exchange(counts[e], 0);
          ++r.unique;
          const U parts =
              split ? std::min(members, ceil_div(n, std::min(n, chunk))) : 1;
          for (U j = 0; j < parts; ++j) {
            const unsigned t = cost[n / parts + (j < n % parts)];
            (t > read_time ? heavy : light).push_back({e, t});
          }
        }
      r.physical += (heavy.size() + light.size()) * page_bytes;
      // No job is cheaper than one read, so the light ones are the sorted end.
      std::stable_sort(heavy.begin(), heavy.end(),
                       [](auto &a, auto &b) { return a.cost > b.cost; });
      for (U g = 0, n = 0; g < c.groups; ++g)
        for (U i = g; i < c.stacks; i += c.groups)
          ends[n++] = unsigned(offset(i, begin));
      std::fill(first.begin(), first.end(), 0);
      for (auto &j : heavy)
        place(j);
      for (auto &j : light)
        place(j);
      U last = 0;
      for (U g = 0, n = 0; g < c.groups; ++g)
        for (U i = g; i < c.stacks; i += c.groups)
          if (const U load = ends[n++] - offset(i, begin))
            last = std::max(last, book(tails[i], begin, c.tr + load));
      r.finish = last;
      ready = book(reduce, last, ns(slots * c.hidden * 4, c.fabric));
    }
    r.ready = book(egress[port], ready, ns(r.out, c.link)) + c.rtt - c.rtt / 2;
    return r;
  }
};
} // namespace hbfsim::pim
