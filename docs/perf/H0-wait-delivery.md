# Why a nominal fast-path run took as long as its zero-injected twin (H0)

Question: on Qwen3-30B (expert weights of all 48 layers registered, 2 input + 2
output tokens, profile `configs/profiles/arch/a3.json`: 4 KiB pages, 20 us read
latency, 1.536 TB/s, charge filter `per_launch_page`) the nominal pass took the
same generation time as the zero-injected pass (2.9436 s against 2.9439 s, see
[fastpath-model.md](fastpath-model.md)) although the device reported a
realized wait of 0.881 s and a critical wait of 2.733 s.

## Answer

1. The zero-injected pass does skip every wait (realized wait 0 in all of its
   runs) and the clock and `time_scale` are right: with a 20 ms read latency the
   nominal pass is 41.3 ms per fused_moe launch longer, 0.90 of the critical wait
   it reports (table below).
2. The 2.733 s critical wait is not the modeled delay. A FAST-path charge is
   `ready - arrival` with `arrival` read before the helper's reservation (the
   charge-filter set lock and the CAS on the shared pool tail). At model scale
   the helper spends milliseconds there, so the charges measure the helper's own
   latency: 14.25 ms of critical wait per launch at 20 us latency, against about
   15.4 ms for the whole zero-injected launch. The per-token time that
   `collect.py` derives from it (1411 ms for 2+2 in fastpath-model.md) is
   therefore not an HBF stall.
3. The modeled 20 us waits are absorbed. A warp waits only for the part of its
   target that is still ahead when it leaves the helper; at 20 us that part is
   almost always gone. Realized wait was 0.88-0.95 s for 2,557,440 charged pages,
   1.7-1.9 % of pages x 20 us. Nominal - zero over four back-to-back pairs:
   -1.5, -1.5, +0.6 and -0.4 ms per request, against an expected delivered delay
   of about 8 ms per request (2.06 x 20 us per launch x 192 launches; 2.06 is the
   per-launch chain measured at 20 ms, ESTIMATED to hold at 20 us).
4. Physically: a modeled wait shorter than the time the warp already spends in
   the helper for that access adds nothing to the instrumented kernel, and the
   zero pass pays the same helper time, so nominal - zero hides it. Waits also
   shorten the helper's own contention: on the micro tier K2 (32 pages per warp
   instruction), a 2 ms latency made the nominal kernel 32.5 ms against 40.6 ms
   zero-injected (before the poll fix).

## Model tier: nominal - zero against read latency

One process per cell, pairs back to back, RTX PRO 6000. Per launch = /192
(48 layers x 2 kernels x 2 forward passes). Realized share = realized wait /
(charged pages x latency). Tokens equal native in every cell. Record:
[fastpath/r0-h0-model-a3-latency-sweep.json](fastpath/r0-h0-model-a3-latency-sweep.json).

| build | latency us | zero gen s | nominal gen s | nominal - zero ms | per launch ms | critical / launch ms | realized s | realized share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| before poll fix | 20 | 2.9560 | 2.9545 | -1.5 | -0.008 | 14.25 | 0.9 | 1.7 % |
| before poll fix | 20 | 2.9489 | 2.9475 | -1.5 | -0.008 | 14.23 | 0.9 | 1.7 % |
| before poll fix | 20 | 2.7787 | 2.7794 | +0.6 | 0.003 | 13.38 | 0.9 | 1.9 % |
| before poll fix | 200 | 2.9489 | 2.9866 | +37.7 | 0.196 | 14.35 | 153.1 | 29.9 % |
| before poll fix | 2000 | 2.9560 | 3.4126 | +456.6 | 2.378 | 15.21 | 3988.8 | 78.0 % |
| before poll fix | 20000 | 2.9560 | 11.2216 | +8265.6 | 43.050 | 45.06 | 51486.9 | 100.7 % |
| after poll fix | 20 | 2.9483 | 2.9480 | -0.4 | -0.002 | 14.23 | 0.9 | 1.7 % |
| after poll fix | 200 | 2.9483 | 2.9807 | +32.4 | 0.169 | 14.41 | 140.1 | 27.4 % |
| after poll fix | 2000 | 2.9483 | 3.2326 | +284.3 | 1.481 | 15.60 | 2687.6 | 52.5 % |
| after poll fix | 20000 | 2.9483 | 10.8744 | +7926.1 | 41.282 | 45.95 | 41810.8 | 81.7 % |

Native generation in the same series: 0.0903 s. The third pair ran about 6 %
faster than the others in both of its cells (same process conditions for the
pair); single-process generation times vary by more than the 20 us effect.

## Micro tier (access_cost_bench, a3 with the read latency varied)

K1: 4,096 warps, each reads its own 16 KiB, i.e. a chain of 4 first-touched 4 KiB
pages; modeled delay max(4 x latency, 16,384 pages x 2.667 ns). Medians of 13
launches; records in [fastpath/](fastpath/).

| build | latency | K1 nominal - zero ms | modeled ms | realized / charged |
|---|---:|---:|---:|---:|
| before poll fix | 20 us | 0.63 | 0.08 | 0.015 |
| before poll fix | 200 us | 8.43 | 0.80 | 2.94 |
| before poll fix | 2 ms | 22.2 | 8.0 | 1.54 |
| poll interval 1 s (diagnostic) | 200 us | 0.99 | 0.80 | 0.30 |
| poll interval 1 s (diagnostic) | 2 ms | 13.0 | 8.0 | 0.82 |
| relaxed instead of acquire poll loads (diagnostic) | 200 us | 9.02 | 0.80 | 2.93 |
| after poll fix (10 ms) | 20 us | 0.67 | 0.08 | 0.015 |
| after poll fix (10 ms) | 200 us | -0.32 | 0.80 | 0.32 |
| after poll fix (10 ms) | 2 ms | 12.8 | 8.0 | 0.82 |

The zero-injected K1 median itself moved between 10.03 and 10.79 ms across
processes, so differences below about 0.7 ms are not resolved. The remaining
1.6x at 2 ms is consistent with occupancy: the rewritten kernel uses 102
registers per thread (native 38), so 3,008 of the 4,096 warps are resident and
the chains of the last 1,088 warps start after the first wave (ESTIMATED from
the register counts; not measured per warp). The rewritten fused_moe kernels use
96 or 128 registers against 40 or 86-94 native.

## Fixed here

- Wait overshoot from host polls: the FAST wait loops read the host-mapped
  shutdown and fault words every 100 us; with thousands of waiting warps those
  reads made a 200 us wait last about three times as long. They are now read
  once per 10 ms (`kLivenessPollIntervalNs`), so modeled waits up to
  milliseconds read no host memory.
- `access_cost_bench` records the wait counters per launch and
  `run_access_cost.py` prints nominal - zero next to the critical wait.

## Not fixed here (owners in the fast-path plan)

- Charges include the helper's latency (arrival read before the reservation):
  wait accounting package (I3).
- In-kernel waits on a dilated kernel are absorbed, and waits on a kernel with
  lower occupancy than native are serialized into more waves: the radical
  prototypes (inline first-touch check; log and settle at the launch boundary).
