# Sharing a link to an HBF pool across FAST clients

Use this guide when GPU kernels read HBF pages through the FAST path.
For a pool that runs part of each MoE expert and returns a vector, follow
[MoE expert commands](../../experiments/pim_pool/README.md). The command
service has its own queues and uses explicit calls from the application.

Select `hbf-pool`, profile `a5-hbf-pool`, in each participating process. Give
both processes the same absolute file path on one Linux host by default. For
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

## GPUs on separate hosts

Set `HBFSIM_SHARED_POOL_TRANSPORT=unix` explicitly on each client and
set `HBFSIM_SHARED_POOL` to its absolute, owner-only Unix socket path.
The broker listens only on a Unix socket in a private directory. Start it
on one coordinator with a fresh state file per job.

```sh
cmake --build build --target hbfsim_pool_broker
job=$(mktemp -d)
build/hbfsim_pool_broker "$job/link" "$job/state"
```

A private SSH stream-local forward from each client can reach that same
socket. For example, from a client with the coordinator path in
`broker_socket`, run the following in the shell that will launch FAST.
Keep the SSH session open for the duration of the job.

```sh
client=$(mktemp -d)
ssh -N -o ExitOnForwardFailure=yes -o StreamLocalBindMask=0177 \
    -L "$client/link:$broker_socket" "$coordinator" &
export HBFSIM_SHARED_POOL_TRANSPORT=unix
export HBFSIM_SHARED_POOL="$client/link"
```

Wait for the local socket before starting the client. The placement and
profile are unchanged. Stop the forwards and broker after the clients
exit, then remove the job directories. Unset
`HBFSIM_SHARED_POOL_TRANSPORT` to restore the default file transport.
A missing Unix socket fails setup without creating a local queue.

Each nonempty demand launch sends its page count, local GPU elapsed
interval and link parameters to the broker. The broker estimates arrival
as its own monotonic receipt time minus the GPU interval. It uses the
same file-backed queue as the single-host path. Transport delay can
change reservation order and spacing. No timestamps from different
hosts are subtracted. Only queueing, the modeled transfer and modeled
round trip contribute to the link charge. The SSH exchange adds real
wall time separately. A broken connection, bad reply, incompatible link
or two-second exchange timeout fails the launch. There is no automatic
retry because the broker may already have reserved the transfer.

### Two-host check

Build `shared_pool_live_test` on both GPU hosts, and the broker on the
coordinator. Each host entry takes the SSH destination, absolute build
directory and the GPU lock file. The test needs noninteractive SSH with
remote stream-local forwarding enabled, and two distinct GPU UUIDs.

```sh
python3 tests/gpu/shared_pool_hosts.py --broker build/hbfsim_pool_broker \
    --host "$host_a" "$build_a" "$lock_a" \
    --host "$host_b" "$build_b" "$lock_b"
```

Both GPUs execute 64 warp reads over 64 pages and check every output
against their native launches. Zero injection must leave the queue
untouched. With separate queues neither transfer waits for the other.
With the same queue both reservations occupy 250 ms at 1 MiB/s, and the
later client must queue behind the earlier one. The check exchanges the
launch order and verifies that the queued client changes as well.
This intentionally slow test link makes overlap observable. Its rate
does not represent a measured interconnect.
