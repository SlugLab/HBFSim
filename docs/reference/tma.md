# Tiled tensor reads with CUDA TMA

HBFSim can time a Tensor Memory Accelerator (TMA) read while the GPU performs the original global-to-shared copy. The issuing lane can continue independent work. The first dependent shared-memory load waits for both the hardware transfer and the modeled HBF service.

## Use TMA in an application

1. Build the CUDA runtime, PTX plugin and matching patched bpftime agent. Include PTX for the target GPU in the application. Use FAST timing with a fixed read latency and bandwidth.
2. Register the **source data** with [`hbfsim_register_device`](../../include/hbfsim/api.h) in `HBFSIM_RANGE_MODE_TIMING` with read permission. The registration can cover part of a tensor. Keep the data and the CUDA context alive until the kernel finishes.
3. In the same context, call `cuTensorMapEncodeTiled` on the host. Copy the 128-byte descriptor to device memory and pass its address to the kernel. Keep the descriptor unchanged during execution. To change the base between launches, call `cuTensorMapReplaceAddress` on the host and copy the updated descriptor before the next launch.
4. Start the registered application through the [bpftime launcher](../../scripts/run_with_bpftime.sh). For example, from the repository root with the default bpftime build directory, replace `./my_app` with the executable and its arguments.

```sh
HBFSIM_BUILD_DIR="$PWD/build" HBFSIM_FAST_IMPL=helper \
  ./scripts/run_with_bpftime.sh -- ./my_app
```

The launcher enables the PTX transformation and the launch gate. A successful TMA manifest has `tensor_map: true`, `instrumented: true` and no unsupported instructions. With registered ranges, the gate requires the transformed kernel even if the descriptor lies outside those ranges. In a launch record, `requires_instrumented_execution` records that requirement. The `modeled` field describes a direct match between a launch argument and a registered range. The device resolves the indirect addresses at issue time.

## Supported PTX and synchronization

Use a single issuing lane, one tiled load per CTA and one CTA-local barrier phase. The supported read is `cp.async.bulk.tensor.Nd.shared::cta.global.tile.mbarrier::complete_tx::bytes` for ranks 1 through 5. Use an unpacked, non-interleaved tensor with a contiguous innermost dimension. The live helper accepts tiles up to 256 KiB, subject to the hardware and available shared memory.

The [complete PTX example](../../tests/fixtures/ptx/tma_tiled_live.ptx) uses the following sequence. The transaction count in `%r3` is the transfer size in bytes. The false branch must immediately repeat the same barrier poll. Both `mbarrier.try_wait` and `mbarrier.test_wait` are supported.

```ptx
fence.proxy.tensormap::generic.acquire.gpu [%rd1], 128;
mbarrier.init.shared::cta.b64 [%r5], 1;
fence.proxy.async.shared::cta;
mbarrier.arrive.expect_tx.shared::cta.b64 %rd3, [%r5], %r3;
cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes
    [%r4], [%rd1, {%r1, %r6}], [%r5];
// Independent work may run here.
poll:
mbarrier.try_wait.shared::cta.b64 %p1, [%r5], %rd3;
@!%p1 bra poll;
ld.shared.u32 %r8, [%r4];
```

The gate tracks descriptor generations by CUDA context and device. Each transformed module holds up to 256 published generations. The device matches all 128 descriptor bytes and computes source spans from the original base, coordinates, extents and strides. It splits each row at registered boundaries. Only in-bounds bytes in registered ranges incur HBF service. Hardware supplies the values and the out-of-bounds fill.

The live path excludes capacity mappings, empirical timing, MQSim, device-side descriptor edits, cluster multicast, im2col, tensor stores and multiple outstanding transfers per CTA. Unsupported PTX patterns produce a coverage rejection. A missing descriptor or an unsupported runtime layout traps on the device.

## Run the checks

For an SM 120 build with CUDA 13, run the following commands from a checkout with the project dependencies available.

```sh
cmake -S . -B build -DHBFSIM_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build --target tma_live_test ptxpass_hbf_plugin tma_gate_refusal_test
ctest --test-dir build -R '^tma_(live(_transform)?|gate_refusal)$' --output-on-failure
```

The transformation test checks the issue and wait positions and rejects a kernel that ignores the wait result. The gate test checks unsupported indirect accesses. The [GPU test](../../tests/gpu/tma_live_test.cpp) loads native PTX and the actual plugin output through the CUDA driver. It verifies the first shared load, every returned word, effective addresses, HBM and HBF byte counts, out-of-bounds tiles, replacement addresses and a zero-wait control. Four GPU timestamps bracket issue, independent work and the first load. Output stores follow the last timestamp.
