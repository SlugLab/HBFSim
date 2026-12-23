#include <hbfsim/pim_pool.hpp>
#include <iostream>
using namespace hbfsim::pim;
void check(bool ok) {
  if (!ok)
    throw std::runtime_error("invariant");
}
int main() {
  Config c;
  c.stacks = 2;
  c.k = 1;
  c.experts = 2;
  c.width = 128;
  Pool p(c);
  auto a = p.issue(0, {{0}, {0}}, false);
  auto b = p.issue(0, {{0}, {1}}, false);
  check(a.read == 3 * 2048 * 128 * 17 / 32 && a.ops == 2 * 6 * 2048 * 128);
  check(a.out == 2 * 2048 * 2 && b.read == 2 * a.read && a.ops == b.ops);
  check(b.ready > a.ready && b.finish >= a.finish + c.tr + b.busy);
  check(Pool(c).issue(0, {{0}, {0}}, false).ready == a.ready);
  check(join(999999, a.ready) == 999999 && join(0, a.ready) == a.ready);
  c.planes = 512;
  c.page = 16384;
  c.tr = 15000;
  check(c.bandwidth() == 559240533333ULL);
  c.sram = 1;
  bool rejected = false;
  try {
    Pool(c).issue(0, {{0}}, false);
  } catch (const std::exception &) {
    rejected = true;
  }
  check(rejected);
  c.sram = 1 << 22;
  c.width = 127;
  rejected = false;
  try {
    Pool bad(c);
  } catch (const std::exception &) {
    rejected = true;
  }
  check(rejected);
  for (auto key : {Key{1, 0, 0}, Key{0, 1, 0}, Key{0, 0, 1}}) {
    rejected = false;
    try {
      combine({0, 0, 0}, {{0}}, key, {{1}});
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    check(rejected);
  }
  Config d;
  d.k = 1;
  d.stacks = 4;
  Rows hot(8, {0});
  auto once = Pool(d).issue(0, hot, true, false),
       spread = Pool(d).issue(0, hot, true, true);
  check(spread.read > once.read && spread.ops == once.ops &&
        spread.ready < once.ready);
  d.sram = 8000;
  auto tiled = Pool(d).issue(0, hot, true);
  check(tiled.tiles == 8 && tiled.ops == once.ops &&
        tiled.read == 8 * once.read);
  d.capacity = 128;
  rejected = false;
  try {
    Pool(d).issue(0, hot, true);
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  check(rejected);
  Config capped;
  capped.stacks = 24;
  capped.limit_power(1200, 8500);
  check(capped.bandwidth() == 546568627450ULL);
  rejected = false;
  try {
    capped.limit_power(300, 8500);
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  check(rejected);
  std::cout << "pim invariants pass\n";
}
