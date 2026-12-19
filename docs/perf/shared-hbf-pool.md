# Sharing a link to an HBF pool across FAST clients

Select `hbf-pool`, profile `a5-hbf-pool`, in each participating process. Give
both processes the same absolute file path on the same Linux host. For
example, run these lines in the shell that launches both clients.

```sh
job=$(mktemp -d /dev/shm/hbfsim.XXXXXXXX)
export HBFSIM_PLACEMENT=hbf-pool
export HBFSIM_SHARED_POOL="$job/link"
export HBFSIM_FAST_PROFILE="$PWD/configs/profiles/arch/a5-hbf-pool.json"
```

Use a different report directory per process. The first valid range creates
the state file with mode 0600. An empty private file also works. The clients
must agree on page size, scaled link transfer time and round trip. Keep the
file in place until both exit, then remove it. Give each new job a fresh path.
Before switching placements, run
`unset HBFSIM_SHARED_POOL HBFSIM_FAST_PROFILE HBFSIM_PLACEMENT`. The per-access helper has
no shared link.

At kernel exit each client submits its transfer count through a mapped
mailbox. A host thread estimates the launch start from the host monotonic
clock minus the kernel's elapsed time. Clients atomically advance the same
queue tail in reservation order. The transfer occupies the link once, and
the round trip adds latency without holding the link. The computed-stall
and settle modes overlap this transfer with kernel execution and local
service. Linked pools use computed stall or settle. The per-page consume-wait
mode cannot reserve the link and traps at kernel entry.
The zero-injected control makes no reservations. Accumulate mode reserves
bandwidth and records the delay without sleeping.

The shared state models link contention at launch granularity. GPU memory,
HBM cache tags and media timing remain local to each context. Explicit
prefetch does not reserve time on this shared demand queue. Concurrent
launches are ordered by their host reservations, which may differ from
GPU issue order. Each client uses one host thread. The host round trip
also costs wall time outside the modeled delay.

Check `shared_link_launches` and `shared_link_queued_ns` in each client's
`fast-settle-report.json`. The latter counts queueing before overlap, so
the added stall can be smaller. Run
`ctest --test-dir build -R '^shared_pool' --output-on-failure` for the CPU
reservation test and the two-process CUDA check. The CUDA check uses two
contexts on one GPU and a deliberately slow link to expose contention.
