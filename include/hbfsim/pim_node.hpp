#pragma once
#include <hbfsim/pim_pool.hpp>

// One tensor-parallel communicator and its local GPU clocks. Input x starts
// sharded on D. A ring all-gather assembles x before rank 0 submits ONE pool
// request. TP splits the remaining intermediate dimension on W4 block
// boundaries. A binary tree reduces local FP32 partials to rank 0. Only there
// is the pool reply added, before RMSNorm. A tree broadcasts the BF16 result.
// Rates are effective scenario inputs, not device measurements.
namespace hbfsim::pim {
struct NodeConfig {
  U ranks = 8, local_width = 384, grain = 32;
  U rails = 8, link = 400000000000ULL, startup = 500;
  U hbm = 3000000000000ULL, ops = 200000000000000ULL;
};
struct RankReceipt {
  U offset = 0, width = 0, bytes = 0, ops = 0, tx = 0, rx = 0, local = 0,
    done = 0;
};
struct NodeReceipt {
  U gather = 0, local = 0, reduced = 0, merged = 0, ready = 0;
  U collective_bytes = 0, queue_ns = 0, local_ops = 0, local_bytes = 0;
  Receipt pool{};
  std::vector<RankReceipt> rank;
};
class Node {
  Config c;
  NodeConfig n;
  U free_ns = 0;
  static U product(U a, U b) {
    if (b && a > UINT64_MAX / b)
      throw std::overflow_error("TP size");
    return a * b;
  }
  void shape(const std::vector<std::vector<float>> &parts, U stride) const {
    if (parts.size() != n.ranks || parts.front().empty() ||
        parts.front().size() % stride)
      throw std::invalid_argument("TP fragments");
    for (auto &p : parts)
      if (p.size() != parts.front().size())
        throw std::invalid_argument("ragged TP fragments");
  }

public:
  Node(Config cfg, NodeConfig node = {}) : c(cfg), n(node) {
    if ((n.ranks != 1 && n.ranks != 8) || !c.hidden || c.hidden % n.ranks ||
        (c.weight_block_bytes != 17 && c.weight_block_bytes != 64) ||
        !n.grain || (c.weight_block_bytes == 17 && n.grain % 32) ||
        n.local_width % n.grain || n.local_width / n.grain < n.ranks ||
        !n.rails || !n.hbm || !n.ops || !n.link)
      throw std::invalid_argument("TP topology or W4 shard");
  }
  // Functional mirrors of the collectives. The caller supplies real
  // token-major rank fragments. No quantization or normalization here.
  std::vector<float>
  gather_values(const std::vector<std::vector<float>> &parts) const {
    U d = c.hidden / n.ranks;
    shape(parts, d);
    std::vector<float> result(product(parts.front().size(), n.ranks));
    for (U row = 0; row < parts.front().size() / d; ++row)
      for (U j = 0; j < n.ranks; ++j)
        std::copy_n(parts[j].begin() + row * d, d,
                    result.begin() + row * c.hidden + j * d);
    return result;
  }
  std::vector<float> merge_values(std::vector<std::vector<float>> parts,
                                  const std::vector<float> &pool) const {
    shape(parts, c.hidden);
    if (pool.size() != parts.front().size())
      throw std::invalid_argument("TP reply");
    auto add = [](auto &dst, const auto &src) {
      for (U i = 0; i < dst.size(); ++i)
        dst[i] += src[i];
    };
    for (U step = 1; step < n.ranks; step *= 2)
      for (U j = 0; j < n.ranks; j += 2 * step)
        add(parts[j], parts[j + step]);
    add(parts[0], pool);
    return std::move(parts[0]);
  }
  // issue() reserves the communicator in call order. One layer completes
  // before reusing this GPU group. Different groups can share one Pool.
  // rank_arrival is absolute; local_duration is per-rank expert time only.
  NodeReceipt issue(Pool &pool, U at, const Rows &rows, bool replicate,
                    bool split = true, const std::vector<U> &rank_arrival = {},
                    const std::vector<U> &local_duration = {}) {
    if ((!rank_arrival.empty() && rank_arrival.size() != n.ranks) ||
        (!local_duration.empty() && local_duration.size() != n.ranks) ||
        rows.empty())
      throw std::invalid_argument("TP arrivals or durations");
    U release = at;
    for (auto t : rank_arrival)
      release = std::max(release, t);
    NodeReceipt r;
    r.rank.resize(n.ranks);
    r.gather = std::max(free_ns, release);
    r.queue_ns = r.gather - release;
    U elements = product(rows.size(), c.hidden);
    U blocks = n.local_width / n.grain;
    std::vector<bool> seen(c.experts);
    U active = 0;
    for (auto &row : rows)
      for (U expert : row) {
        if (expert >= c.experts)
          throw std::invalid_argument("TP expert");
        if (!seen[expert]) {
          ++active;
          seen[expert] = true;
        }
      }
    // Each sender uses one directed injection rail. Startup is a per-round
    // cost. Shared rails serialize payloads; independent rails can overlap.
    // queue_ns sums request waiting times and is NOT critical-path time.
    std::vector<U> rails(std::min(n.rails, n.ranks));
    auto send = [&](U src, U dst, U bytes, U t) {
      U &tail = rails[src % rails.size()];
      const U arrival = arch::sat_add(t, n.startup);
      auto slot = arch::tail_step(tail, arrival, ns(bytes, n.link));
      r.queue_ns += slot.start - arrival;
      r.rank[src].tx += bytes;
      r.rank[dst].rx += bytes;
      r.collective_bytes += bytes;
      return tail = slot.end;
    };
    for (U round = 1; round < n.ranks; ++round) {
      U barrier = r.gather;
      for (U j = 0; j < n.ranks; ++j)
        barrier =
            std::max(barrier, send(j, (j + 1) % n.ranks,
                                   product(elements / n.ranks, 2), r.gather));
      r.gather = barrier;
    }
    U offset = 0;
    for (U j = 0; j < n.ranks; ++j) {
      auto &g = r.rank[j];
      g.offset = offset;
      g.width = n.grain * (blocks / n.ranks + (j < blocks % n.ranks));
      offset += g.width;
      // Local full-batch reuse. W4 cost includes one scale byte per
      // 32 weights; count two operations per multiply-accumulate.
      U matrix = product(c.hidden, g.width);
      const U weight_bytes = c.weight_block_bytes == 64
                                 ? product(matrix, 6)
                                 : product(matrix / 32, 51);
      g.bytes = product(weight_bytes, active);
      g.ops = product(product(matrix, 6), product(rows.size(), c.k));
      r.local_bytes += g.bytes;
      r.local_ops += g.ops;
      U dt = local_duration.empty()
                 ? std::max(ns(g.bytes, n.hbm), ns(g.ops, n.ops))
                 : local_duration[j];
      g.local = arch::sat_add(r.gather, dt);
      r.local = std::max(r.local, g.local);
    }
    r.pool = pool.issue(r.gather, rows, replicate, split);
    // Synchronous tree rounds. Add reads two FP32 vectors and writes one.
    r.reduced = r.local;
    for (U step = 1; step < n.ranks; step *= 2) {
      U barrier = r.reduced;
      for (U dst = 0; dst < n.ranks; dst += 2 * step)
        barrier = std::max(
            barrier, send(dst + step, dst, product(elements, 4), r.reduced));
      r.reduced = arch::sat_add(barrier, ns(product(elements, 12), n.hbm));
    }
    // One FP32 local input plus one BF16 pool input, BF16 output.
    r.merged = arch::sat_add(join(r.reduced, r.pool.ready),
                             ns(product(elements, 8), n.hbm));
    r.ready = r.rank[0].done = r.merged;
    for (U step = n.ranks / 2; step; step /= 2) {
      U barrier = r.ready;
      for (U src = 0; src < n.ranks; src += 2 * step) {
        U dst = src + step;
        r.rank[dst].done = send(src, dst, product(elements, 2), r.ready);
        barrier = std::max(barrier, r.rank[dst].done);
      }
      r.ready = barrier;
    }
    free_ns = r.ready;
    return r;
  }
};
} // namespace hbfsim::pim
