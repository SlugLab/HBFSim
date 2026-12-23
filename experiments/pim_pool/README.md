# Expert commands in HBFSim

This opt-in host model shares the architecture pool FIFO and remaining-wait arithmetic. It has no effect on existing CUDA interceptors, device ABI or MQSim. Compile in a tree with the pinned bpftime checkout.

```sh
cmake -S . -B build-pim -DHBFSIM_ENABLE_CUDA=OFF -DHBFSIM_ENABLE_MQSIM=OFF -DHBFSIM_ENABLE_PIM_POOL=ON
cmake --build build-pim -j2 --target hbfsim_pim_replay pim_pool_test hbfsim_arch_pool_tests
ctest --test-dir build-pim -R '^(pim_pool|arch_pool)$' --output-on-failure
mkdir -p output-pim && cd output-pim
../build-pim/hbfsim_pim_replay /path/to/routes.csv /path/to/gpu.txt >replay.csv
```

The driver expects the B16 fixture with header step,layer,row,e0,...,e7 and contiguous zero-based indices. Each layer has sixteen rows with eight distinct expert IDs from 0 to 127. GPU input has 48 lines, each with three whitespace-separated durations in ns for the first half, second half and full batch. The driver writes pool_ns.txt, weight_ns.txt and layers.csv for the first step. Use a fresh output directory. The API accepts other dimensions through Config. Synthetic examples use seed 2312, uniform sampling without replacement per token and a fresh stream per batch size.

A Pool owns stack tails, full-duplex links and separate fanout and reduction tails. Each issue describes one routed layer with one immutable weight version. Submit commands in arrival order. combine rejects mismatched keys. An expert job reads its aligned gate, up and down slices once. Work scales with routed slots. The model charges 17 bytes per 32 weights, rounds physical reads to pages, and charges one pipeline fill per active stack per tile. Each job overlaps its own arithmetic with media transfer. Input uses two bytes per coordinate and four per route. Internal traffic counts a two-byte input and four-byte partial per routed coordinate. A reduced output costs two bytes per coordinate. Input, fanout, compute, reduction and reply are sequential within a tile. Simultaneous commands may overlap at different resources. A capacity violation rejects the command. SRAM limits bound staged input, intermediate and controller output. They do not model a concrete accumulator microarchitecture.

Placement 0 is static EP. Placement 1 greedily schedules whole experts in descending service time among eligible replicas. Placement 2 also divides hot jobs at the compute crossover, charging extra reads. Groups partition stacks by index modulo groups. Replication across servers and shared replicas both occupy storage. The driver compares isolated pools, shared commands, in-order and merged returns, and observed-gap scheduling. Zero GPU samples limit a row to pool service. Synthetic attention and local durations are sensitivity assumptions. Report each client's finish, avoid counting the two logical halves of whole twice, and interpret unique as the sum of distinct experts per tile. Empty wait fields in private_ping are unavailable.

This PoC assumes perfect control visibility at dispatch, a pipelined media backend, and fixed service rates. It excludes physical NIC transport, routing-controller compute, wear, thermal throttling, activation-function and normalization overhead. Phase decisions model an upper bound on the information available to a coordinating controller. The outputs are workload-specific timing predictions. A separate CUDA fixture consumes the emitted deadlines to check residual waiting against physical GPU work.

Config::limit_power converts an installation budget to a per-stack read cap with equal power sharing. Apply it to the full stack count before partitioning private pools. The power24 fixture uses 1,200 W total, 200 W fixed and 4.5 W logic per stack, with 8.5 pJ per read bit. It holds routes, local work, activation traffic and compute rate identical to jitter24. It is an energy constraint, not a validated cooling model.

mixed.csv uses the 24-stack setup. A B48 decoder requests four steps while another client submits 886 prefill tokens. This service-only trace uses one shared pool, identical seeded rows, independent client dependencies and no GPU delay. Chunk 0 omits prefill. Chunk 1 denotes adaptive dispatch of 32 tokens while decoding is active, then the remainder on receipt of the decoder completion notification. Other values specify fixed prefill chunk sizes. A chunk must finish all layers before the next chunk begins. Input submission wins a simultaneous arrival. Times exclude attention and all other non-pool work.
