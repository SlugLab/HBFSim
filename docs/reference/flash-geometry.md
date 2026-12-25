# Detailed HBF geometry and flash effects

Comprehensive timing sends requests to MQSim. This note documents the media
geometry behind [`a3-flash.json`](../../configs/profiles/arch/a3-flash.json),
the profile keys it uses, and the flash effects the Fast path can add to its
latency and bandwidth model.

## Geometry

| Item | Value | Source |
|---|---|---|
| Host channels per cube | 16 | OCP HBF specification 0.7, Table 2 |
| NAND dies per cube | 16 | specification, Table 3 |
| Page | 4 KiB | specification, section 4.1 |
| Banks per die and channel | 32 | derived, see below |
| Independent banks | 16 x 16 x 32 = 8,192 | |
| Array read (tR) | 20 us | assumption: the specification leaves tR to the vendor |
| Data bus per channel | 97.5 GB/s, one page in 42 ns | 1.536 TB/s over 16 channels (speed grade 2) |
| Cube bandwidth cap | 1.536 TB/s | specification, Table 4 |
| Page buffers per bank | 2 | specification, section 5.3.1 ("two cache buffers for each bank") |

A bank reads one page at a time, so a cube with B banks delivers at most
B x 4 KiB / tR. The organization the specification draws as an example (16
channels, 4 dies per channel, 16 banks per die: 1,024 banks) gives 210 GB/s at
20 us and needs tR below 2.7 us for speed grade 2. All 16 dies on every channel
with 16 banks each give 4,096 banks and 839 GB/s. Speed grade 2 at 20 us needs
at least 7,500 banks, hence 32 per die and channel. Section 11.1 of the
specification describes the same rule: bandwidth is maximal when a transfer
covers all parallel planes of all channels.

Pages are striped channel first, then bank (CWDP): page p is on bank p mod
8,192. MQSim starts one die per chip at a time, so a bank is one MQSim chip.

## Profile keys

| Key | Meaning | Default |
|---|---|---|
| `chips_per_channel` | independent units per channel | 1 |
| `read_command_ns` | commands do not occupy the data bus and take this long | unset: ONFI timing, 290 ns of bus time per command |
| `page_buffers_per_bank` | pages a bank keeps: a repeated read needs no array read | 0 |
| `request_bytes` | bytes one read request moves, a power of two from 64 to `page_bytes` | unset: `page_bytes` |

With the defaults, dies of one channel do not overlap their reads and a page is
read again for every request. The older profiles keep that behavior.

`flash_geometry_test` checks one read (20.06 us), bank conflicts, the page
buffers and a sequential stream (1.52 TB/s).

## Requests smaller than a page

The OCP specification lets a host read a 4 KiB page in commands of 64 bytes (section
5.3.1). `request_bytes` sets the size of one request in Comprehensive. The page keeps its
bank and its array read. MQSim simulates the array read, and later requests to a page that
is still in a buffer of its bank skip it.

MQSim counts sectors of 512 bytes and whole nanoseconds, so it cannot time the transfer of
64 bytes (0.67 ns on a channel of 96 GB/s). With `request_bytes` the adapter times every
transfer in femtoseconds: one first-come first-served queue per channel, then the aggregate
bandwidth of the profile. Requests served from a page buffer pay their transfer too. Each
request has no further cost on the data bus, because commands have their own path.

Without the key, one request reads `page_bytes` with the timing of MQSim. With
`request_bytes` equal to `page_bytes`, 4,000 random reads complete within 230 ns of that
timing (11 ns on average). `request_size_test` checks both, and the stream bandwidth at
64 B, 512 B, 1 KiB and 4 KiB. The key needs a profile without `pools`. Capacity ranges
refuse it when it is below `page_bytes`.

## Bank queues

The default Fast path assigns each 4 KiB page to a bank by page number.
Each bank reads one page at a time. Fast starts with 8,192 banks and doubles
the count until the banks can sustain the configured bandwidth at the given
read latency. A 20 µs read at 1.536 TB/s needs about 7,500 concurrent reads.

Set `HBFSIM_FAST_BANKS=0` before rewriting to disable bank queues. The
`fast_banks` field in the manifest records whether the pass emitted the
instructions. The runtime enables them for a single L2-cached HBF pool.
LinkRemote, uncached profiles and profiles with multiple pools use other paths.

### Transfer order

A request to a busy bank can take longer than a later request to an idle
bank. In [page_ready](../../include/hbfsim/fast_settle.hpp), Fast counts all
transfers on the pool and tracks the latest completion of requests that
had to wait for a bank. While one of these reads is pending, independent
reads can go first. Once the cumulative transfer time extends past that
completion, Fast also accounts for the bandwidth used by the delayed reads.
A striped stack charges one transfer per page in reservation order.

The GPU spreads reservations over several counters to reduce contention.
Each counter tracks aggregate progress at its share of the rate. An idle
counter can serve its first group at the full rate. A small burst across
several idle counters can therefore finish early. The estimate applies to
the completion of a batch. Individual pages can complete in a different
order from a controller simulation.

### Effect on short launches

Without bank queues a fused_moe launch that reads few pages comes out too short:
Qwen3-30B's first projection at one token needs up to four pages of one bank, which
takes 80 us instead of 20 us plus the transfers.

## Flash effects on the Fast path

Set `HBFSIM_FAST_FLASH=1` before the kernels are rewritten and configure a
live context with `hbfsim_flash_configure`
([`api.h`](../../include/hbfsim/api.h)). The arithmetic is in
[`fast_flash.hpp`](../../include/hbfsim/fast_flash.hpp).

| Effect | Fields |
|---|---|
| Read time of each page, for retries or for latencies another model computed | `page_latency_ns` |
| One queue per bank and a data bus per channel behind them | `banks`, `stripe_shift`, `channels` |
| Program windows: a unit of banks is busy `busy_ns` out of every 2^`busy_period_log2` ns | `busy_*`, `unit_shift` |
| Program suspend: the longest time a read waits for a window | `busy_cap_ns` |
| Reads issued before the kernel asks (a prefetch of the same pages) | `lead_ns` |
| Claim and ready time of every page | `trace`, read with `hbfsim_flash_trace_read` |

The option replaces the bank queues above; the banks it uses are those of the
configuration. It works on pools of one stack without an HBM cache. It adds up to five
atomics per first touch and no call. A page is ready when it has left its
channel's bus, and never before its slot in the pool's queue. Use it with the
default in-kernel wait: the bank and bus queues need claims in real time, and the
computed stall claims in each thread's own virtual time, which makes the queues
too long. `hbfsim_flash_launches_read` returns the time each kernel held the GPU.

## Comparing Fast with MQSim

An online Comprehensive run stretches the request times, because each request
waits for a host round trip. To compare the two models, use equal arrival
times: record when Fast requests each page (`trace`, read with
`hbfsim_flash_trace_read`) and feed the pages to MQSim at those times. The page
latencies MQSim returns can go back to the GPU through `page_latency_ns`.

In MQSim a retry goes to the back of its bank's queue. In Fast the bank
finishes the page first.
