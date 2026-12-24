# Host cost per launch

Every kernel launch of an application passes the launch gate and the bpftime
agent. Both decide whether the launch runs the original kernel, runs the
rewritten one, or is refused, and the decision is recorded. An LLM request with
a mixture-of-experts model makes thousands of launches and keeps the launching
thread busy, so host work per launch shows directly in the request time.

## What a launch does

The first launch of a kernel is inspected in full: module identity, kernel
name, parameter layout, pass manifest, registered ranges, policy. The result
depends on the individual launch only through the range policy of each pointer
argument, so the gate keeps it
([launch_plan.hpp](../../src/cuda_runtime/launch_plan.hpp)):

1. The driver is asked for the function's module and name. If they
   differ from the remembered ones, the handle was reused and the kernel is
   inspected again.
2. The pointer arguments are read and looked up in a sorted index of the
   registered ranges. The remembered decision for that combination applies.
3. A rewritten kernel is checked for its control binding, as before.
4. The record is queued: 16 bytes that name the decision's text and the address.

Everything else a decision depends on starts a new epoch, which drops the
remembered decisions of all threads: registering, removing or retiring ranges,
activating a timing session, loading or unloading a module through the gate,
binding or unbinding a rewritten kernel, a new line in the pass manifest. A
change of `HBFSIM_INSTRUMENTATION_POLICY`, `HBFSIM_PLACEMENT` or
`HBFSIM_PASS_MANIFEST_PATH` in the running process is noticed too. For kernels
already decided the manifest file is looked at once per millisecond. Refusals
are never remembered.

The agent keeps the same kind of table for its own question, whether a kernel
is redirected (`patches/bpftime/0010`,
`attach/nv_attach_impl/launch_routes.hpp`).

## Coverage records

`HBFSIM_COVERAGE_PATH` still receives one JSON line per launch, in order. The
lines of repeated launches are written by a background thread within
`HBFSIM_COVERAGE_FLUSH_MS` (200 ms). Until then they are in
`<coverage>.queue-<pid>`, a small file that is mapped shared, so they survive a
killed process. `run_with_bpftime.sh` moves what is left into the coverage file;
outside of it, run `scripts/recover_coverage.py <coverage>`. A refusal is on disk
with everything before it when the launch returns.

`benchmarks/cuda/host_launch_bench.cu` measures the time to issue one launch.
Leave out the first launches after a session is opened or closed: every kernel
is inspected again then.
