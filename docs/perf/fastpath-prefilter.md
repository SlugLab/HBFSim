# FAST-path pre-filter (R-C)

An inline check that the PTX pass places before every rewritten global access,
so that the device helper `__hbfsim_resolve` is called only when its result
is not already known for the current launch. The helper itself is unchanged in
what it charges and waits; the check only removes calls.

Switch: `HBFSIM_FAST_PREFILTER=1` (check reloads its launch constants at every
access) or `=2` (launch constants loaded once at function entry). Unset or any
other value: the pass emits exactly what it emitted before and the runtime
builds nothing. The variable must be set both where the pass runs (the
application process, or `prepare_triton_ptx.py` when PTX is staged) and in
the application process (the runtime builds the cells).

## When a call is skipped

The runtime keeps one 64-bit word per cell of 2^shift bytes over the hull of
the registered ranges (2^shift = smallest page of the FAST ranges), plus one
word for accesses outside the hull (`include/hbfsim/fast_prefilter.hpp`).
A lane skips the call if its word holds the epoch of this launch
(launch number + 1). A lane that called the helper stores the epoch into its word
only if the helper returned Ready with `ResolveResult::reserved == 1`, which
the helper sets only when the call's outcome is fixed for the rest of the
launch:

- the page went through the per-launch charge filter of the architecture
  pools (a profile with `charge_filter: per_launch_page`, e.g.
  `configs/profiles/arch/a3.json`): every later access of that page in the
  launch is a filter repeat, which charges nothing and waits for the first
  touch's ready time; the mark is stored after the caller's own call
  returned, i.e. after its wait;
- or the access lies outside every range;

and, in both cases, request accounting and the eval-delay experiment are off
(both count every lane). Profiles without the filter (the Flash profile), the
MQSim / hybrid paths, capacity ranges and timing futures never mark in-range
cells, so their behaviour is unchanged.

Cells that may hold bytes of two pages, of a non-FAST range, or of a range
only partly, are set to NEVER (always call). A hull larger than 64 Mi cells is
not pre-filtered.

## Results (RTX PRO 6000, records under [fastpath/](fastpath/), rows in [fastpath.md](fastpath.md))

Charged pages, modeled ns and request-accounting counters per launch are
identical with and without the pre-filter on every micro case (a3 and Flash),
and every kernel-tier output is bitwise equal to native.

| tier / case | integration/main | pre-filter | pre-filter + loop-free pool tail (diagnostic, not committed) |
|---|---:|---:|---:|
| micro a3 K4 zero (in range, accounting off) | 7.822 ms (479x) | 6.563 ms (391x) | 0.441 ms (26.5x) |
| micro a3 K5 zero | 40.510 ms (846x) | 17.685 ms (368x) | 0.500 ms (10.2x) |
| micro a3 K6 zero (out of range) | 1.494 ms (89x) | 0.262 ms (15.6x); 0.225 ms with =2 | - |
| fused_moe M2 w13 zero, accounting off | 32.088 ms (603x) | 33.380 ms (627x) | 0.256 ms (4.8x) |
| fused_moe M32 w13 zero | 106.365 ms (225x) | 111.148 ms (235x) | 1.305 ms (2.8x) |
| fused_moe M256 w13 zero | 143.664 ms (182x) | 132.666 ms (168x) | 1.711 ms (2.2x) |

Reading: on the a3 pool path the remaining cost after the pre-filter is the
first touch of each page, i.e. the helper's reservation on the pool stack
tail (`arch_pool.hpp` `reserve_tail`, a compare-and-swap retry loop). With
that loop replaced by a loop-free reservation in a diagnostic build, the
pre-filter brings the fused_moe kernel to 2.2-5.3x of native; the loop-free
tail alone gives 19.5-38.5x.

At M >= 32 the pre-filter charges exactly the distinct pages of the launch;
integration/main charges 0.02-0.46 % more in these runs because the 4-way charge filter
evicts a same-launch entry when a set is full and the next touch of the
evicted page charges again. A pre-filtered access does not reach the filter.

## Limits

- Registering or removing ranges while instrumented kernels of the same
  context run is not supported with the pre-filter on: the cells are rebuilt
  in place.
- With CUDA graphs only the numbering of the launches was changed
  ([cuda-graphs.md](../reference/cuda-graphs.md)); the pre-filter was not run there.
- With request accounting on, every access still calls the helper.