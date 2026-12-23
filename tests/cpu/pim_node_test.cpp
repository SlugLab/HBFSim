#include <cmath>
#include <hbfsim/pim_node.hpp>
#include <iostream>
using namespace hbfsim::pim;
void check(bool ok) {
  if (!ok)
    throw std::runtime_error("TP invariant failed");
}
template <class F> void reject(F fn) {
  try {
    fn();
  } catch (const std::invalid_argument &) {
    return;
  }
  check(false);
}
// Two independently routed rows. The reference runs unsplit gate/up/down.
// The split path executes all rank offsets and adds the pool reply once.
void check_expert() {
  Config c;
  c.hidden = 32;
  c.width = 128;
  c.k = 2;
  c.experts = 4;
  NodeConfig n;
  Pool pool(c);
  Node tp(c, n);
  Rows routes{{1, 2}, {3, 2}};
  auto r = tp.issue(pool, 0, routes, true);
  std::vector<float> x(2 * c.hidden);
  for (U i = 0; i < x.size(); ++i)
    x[i] = float(int(i % 11) - 5) / 8;
  std::vector<std::vector<float>> input(8);
  for (U i = 0; i < x.size(); ++i)
    input[i % c.hidden / (c.hidden / 8)].push_back(x[i]);
  check(tp.gather_values(input) == x);
  auto slice = [&](U first, U width) {
    std::vector<float> result(x.size());
    for (U row = 0; row < 2; ++row)
      for (U slot = 0; slot < c.k; ++slot) {
        U expert = routes[row][slot];
        auto weight = [&](U i, U j, U a) {
          return float(int((i * 13 + j * 7 + expert * 5 + a * 3 + i * j) % 17) -
                       8) /
                 32;
        };
        for (U j = first; j < first + width; ++j) {
          float g = 0, u = 0;
          for (U i = 0; i < c.hidden; ++i) {
            g += weight(i, j, 1) * x[row * c.hidden + i];
            u += weight(i, j, 2) * x[row * c.hidden + i];
          }
          float y = g * u / (1 + std::exp(-g)) * (slot ? 0.75f : 0.25f);
          for (U i = 0; i < c.hidden; ++i)
            result[row * c.hidden + i] += weight(i, j, 3) * y;
        }
      }
    return result;
  };
  auto ref = slice(0, c.width + n.local_width);
  auto pooled = slice(0, c.width);
  std::vector<std::vector<float>> partials;
  for (auto &rank : r.rank)
    partials.push_back(slice(c.width + rank.offset, rank.width));
  auto error = [&](const std::vector<float> &actual) {
    double scale = 0, sum = 0;
    for (U i = 0; i < actual.size(); ++i) {
      scale += ref[i] * ref[i];
      sum += std::pow(actual[i] - ref[i], 2);
    }
    return std::sqrt(sum / scale);
  };
  check(error(tp.merge_values(partials, pooled)) < 1e-5);
  // Model the common bug of injecting one replica of the reply per rank.
  for (auto &v : pooled)
    v *= 8;
  check(error(tp.merge_values(partials, pooled)) > 0.1);
}
int main() {
  check_expert();
  Config c;
  Rows routes{{0, 1, 2, 3, 4, 5, 6, 7}, {0, 1, 2, 3, 4, 5, 6, 8}};
  NodeConfig n;
  n.ranks = 1;
  Pool p1(c);
  Node solo(c, n);
  auto one = solo.issue(p1, 100, routes, true, false);
  check(one.collective_bytes == 0 && one.gather == 100 && one.rank.size() == 1);
  check(one.pool.ready == Pool(c).issue(100, routes, true, false).ready);
  check(one.ready == one.merged &&
        one.ready > std::max(one.local, one.pool.ready));
  n.ranks = 8;
  Pool p8(c);
  Node tp(c, n);
  auto eight = tp.issue(p8, 100, routes, true, false);
  U elements = 2 * c.hidden;
  check(eight.rank.size() == 8 && eight.local_ops == one.local_ops &&
        eight.local_bytes == one.local_bytes);
  check(eight.local_ops == 6 * c.hidden * n.local_width * 16);
  check(eight.local_bytes == 9 * c.hidden * n.local_width * 3 * 17 / 32);
  check(eight.pool.ops == one.pool.ops && eight.pool.in == one.pool.in);
  check(eight.rank[0].width == 64 && eight.rank[7].width == 32);
  check(eight.rank[0].ops == 2 * eight.rank[7].ops);
  check(eight.collective_bytes == 7 * elements * (2 + 4 + 2));
  check(eight.local > eight.gather && eight.gather > 100);
  check(eight.gather == 100 + 7 * (n.startup + ns(elements / 4, n.link)));
  check(eight.reduced ==
        eight.local + 3 * (n.startup + ns(4 * elements, n.link) +
                           ns(12 * elements, n.hbm)));
  check(eight.ready ==
        eight.merged + 3 * (n.startup + ns(2 * elements, n.link)));
  check(eight.ready > eight.merged &&
        eight.merged > std::max(eight.local, eight.pool.ready));
  U tx = 0, rx = 0;
  for (auto &r : eight.rank) {
    tx += r.tx;
    rx += r.rx;
    check(r.done <= eight.ready);
  }
  check(tx == eight.collective_bytes && tx == rx);
  NodeConfig even = n;
  even.grain = 1;
  reject([&] { Node bad(c, even); });
  Config bf = c;
  bf.weight_block_bytes = 64;
  Pool pb(bf);
  Node full(bf, even);
  auto b = full.issue(pb, 100, routes, true, false);
  check(b.local_bytes == b.pool.physical &&
        b.local_bytes == 9 * 3 * c.hidden * 384 * 2);
  check(b.local_bytes * 17 == eight.local_bytes * 64);
  check(b.collective_bytes == eight.collective_bytes &&
        b.local_ops == eight.local_ops);
  for (auto &rank : b.rank)
    check(rank.width == 48 && rank.bytes * 8 == b.local_bytes);
  // BF16 shards can have an odd number of elements. Avoid rounding down before
  // scaling.
  bf.hidden = 40;
  even.local_width = 25;
  Pool odd_pool(bf);
  auto odd = Node(bf, even).issue(odd_pool, 100, routes, true, false);
  check(odd.local_bytes == 9 * 3 * 40 * 25 * 2);
  bf.weight_block_bytes = 18;
  reject([&] { Node bad(bf, even); });
  auto queued = tp.issue(p8, 100, routes, true, false);
  check(queued.gather > eight.ready && queued.queue_ns > 0);
  NodeConfig narrow = n;
  narrow.rails = 1;
  Pool pn(c);
  auto slow = Node(c, narrow).issue(pn, 100, routes, true, false);
  check(slow.gather > eight.gather && slow.queue_ns > eight.queue_ns &&
        slow.ready > eight.ready);
  check(slow.collective_bytes == eight.collective_bytes &&
        slow.pool.ops == eight.pool.ops);
  std::vector<U> launch(8, 100), duration(8, 40);
  launch[7] += 100000;
  duration[3] = 900000;
  Pool pd(c);
  auto delayed =
      Node(c, n).issue(pd, 100, routes, true, false, launch, duration);
  check(delayed.gather == eight.gather + 100000);
  check(delayed.local == delayed.gather + 900000 &&
        delayed.ready > delayed.local);
  check(delayed.rank[3].local == delayed.local);
  auto data =
      std::vector<std::vector<float>>(8, std::vector<float>(c.hidden / 8));
  for (unsigned j = 0; j < 8; j++)
    for (auto &v : data[j])
      v = float(j);
  auto x = tp.gather_values(data);
  for (unsigned i = 0; i < c.hidden; ++i)
    check(x[i] == float(i / (c.hidden / 8)));
  std::vector<std::vector<float>> frag(8, std::vector<float>(c.hidden, 1));
  std::vector<float> reply(c.hidden, -7);
  frag[3][42] = 12;
  auto out = tp.merge_values(frag, reply);
  check(out[0] == 1 && out[42] == 12);
  // Missing a single coordinate or rank invalidates the command.
  frag[3].pop_back();
  reject([&] { tp.merge_values(frag, reply); });
  data.pop_back();
  reject([&] { tp.gather_values(data); });
  reject([&] { tp.issue(p8, 100, routes, true, false, {100}); });
  reject([&] { tp.issue(p8, 100, routes, true, false, {}, {20}); });
  auto invalid = n;
  invalid.local_width = 128;
  reject([&] { Node bad(c, invalid); });
  invalid = n;
  invalid.rails = 0;
  reject([&] { Node bad(c, invalid); });
  invalid = n;
  invalid.ranks = 3;
  reject([&] { Node bad(c, invalid); });
  std::cout << "TP rank, queue, value and synchronization checks passed\n";
}
