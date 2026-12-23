#include <hbfsim/pim_node.hpp>
using namespace hbfsim::pim;
namespace {
struct Session {
  Config profile;
  Pool pool;
  Node node;
  U clock = 0;
  Session(Config c, NodeConfig n) : profile(c), pool(c), node(c, n) {}
};
} // namespace
extern "C" void *pim_create(U ranks, U block, U stacks, U link, U ops,
                            U tensor) {
  try {
    Config c;
    c.stacks = stacks;
    c.weight_block_bytes = block;
    c.link = link;
    c.ops = ops;
    if (tensor) {
      c.route_bytes = 6;
      c.result_bytes = 4;
    }
    NodeConfig n;
    n.ranks = ranks;
    n.grain = block == 64 ? 1 : 32;
    return new Session(c, n);
  } catch (...) {
    return nullptr;
  }
}
extern "C" void pim_close(Session *s) { delete s; }
extern "C" int pim_submit(Session *s, U layer, U count, const unsigned *ids,
                          U *out) {
  if (!s || !ids || !out || !count || count > 4096 || layer >= 48)
    return 1;
  try {
    Rows rows;
    for (U j = 0; j < count; ++j)
      rows.emplace_back(ids + j * 8, ids + (j + 1) * 8);
    auto at = s->clock;
    auto r = s->node.issue(s->pool, at, rows, true, false);
    auto &p = r.pool;
    U values[] = {r.ready - at, p.physical,         p.ops,
                  p.in + p.out, r.collective_bytes, r.local_bytes,
                  p.unique,     r.queue_ns,         p.ready - at,
                  r.local - at, r.gather - at,      r.reduced - at,
                  r.local_ops};
    std::copy(std::begin(values), std::end(values), out);
    s->clock = r.ready;
    return 0;
  } catch (...) {
    return 2;
  }
}
// A network broker owns one media timeline across all client connections.
extern "C" int pim_remote(Session *s, U at, U layer, U count,
                          const unsigned *ids, U *out) {
  if (!s || !ids || !out || !count || count > 4096 || layer >= 48)
    return 1;
  try {
    Rows rows;
    for (U j = 0; j < count; ++j)
      rows.emplace_back(ids + j * 8, ids + (j + 1) * 8);
    auto isolated = Pool(s->profile).issue(at, rows, true, false);
    auto p = s->pool.issue(at, rows, true, false);
    U values[] = {p.ready - at,
                  p.physical,
                  p.ops,
                  p.in + p.out,
                  0,
                  0,
                  p.unique,
                  hbfsim::arch::wait_ns(p.ready, isolated.ready),
                  p.ready - at,
                  0,
                  0,
                  0,
                  0};
    std::copy(std::begin(values), std::end(values), out);
    return 0;
  } catch (...) {
    return 2;
  }
}
