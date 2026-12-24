# HBFSim

**一个在真实 GPU 上运行真实 LLM 负载的快速 HBF 模拟器。**

[设计目标](#question) · [总体架构](#architecture) · [放置方式](docs/reference/placements.md) · [v1.1 发布说明](docs/releases/v1.1.0.md)

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![CI](https://github.com/SlugLab/HBFSim/actions/workflows/ci.yml/badge.svg)](https://github.com/SlugLab/HBFSim/actions/workflows/ci.yml)
[![arXiv:2609.09800](https://img.shields.io/badge/arXiv-2609.09800-b31b1b.svg)](https://arxiv.org/abs/2609.09800)

[English](README.md) | **简体中文**

HBFSim 是一个全面评估 High-Bandwidth Flash（**HBF**）的平台，HBF 是第一个把 NAND flash 堆叠在加速器封装内的内存层，有着媲美 HBM 的带宽和 SSD 的容量。首批 HBF 器件预计在 2027 年初送样。HBFSim 以极低的模拟代价在真实 GPU 上正常执行完整 LLM（如 Qwen3-30B），并在执行过程中对这个应用施加 HBF 的延时、容量与热效应。

📖 [HBF 快速介绍](#hbf-intro) \
📦 [主要特性](#features) \
🚀 [快速开始](#quickstart) \
⚙️ [工作原理](#mechanisms) \
📄 [我们的论文](https://arxiv.org/abs/2609.09800) \
📝 [TODO.md 里还没做完的工作](TODO.md)

## 选择 HBF 放置方式

用 `--placement` 选择 HBF 的放置方式，可以输入全名、短名或单个字母。快速路径默认让内核在首次需要某一页时等待，直到该页的模拟就绪时间。启用缓存时，缓存状态跨内核保留。两个进程还可以共享通往 HBF 池的链路。

| 放置方式 | 短名 | 数据如何存放 |
|---|---|---|
| `hbf-only` | `hbf`、`h` | 选中的权重全部放在封装内的 HBF。 |
| `side-by-side` | `side`、`s` | HBM 和 HBF 并排，分别存放不同权重。 |
| `daisy-chain` | `daisy`、`d` | HBM 和 HBF 串接，HBM 缓存 HBF 页。 |
| `interleaved` | `interleave`、`i` | 每个栈内的 HBM 和 HBF 共享硅通孔（TSV），连续的 4 KiB 页轮流映射到各栈。 |
| `hbf-pool` | `pool`、`p` | 多个客户端共享通往外部 HBF 池的链路，各自保留独立的 HBM 缓存。 |

详见[放置方式](docs/reference/placements.md)和[计时模式](docs/perf/fast-timing-modes.md)。早期功能和测量记录见 [v1.0 发布说明](docs/releases/v1.0.0.md)。

## [v1.1](docs/releases/v1.1.0.md) 之后的更新

- [FAST 计时](docs/perf/fast-timing-modes.md#the-in-kernel-wait-default)现在在全部五种放置方式上默认在内核里等待，等待发生在内核首次需要某一页的位置。少数内核内等待覆盖不到的内核使用旧的计算停顿方法。设置 `HBFSIM_FAST_CONSUME=slack` 可全部改用计算停顿。
- [Bank 队列](docs/reference/flash-geometry.md#bank-queues)：在四种封装内放置方式中，一个闪存 bank 一次只读一页。这一项默认开启，在改写内核之前设置 `HBFSIM_FAST_BANKS=0` 可以关掉。
- [CUDA graph](docs/reference/cuda-graphs.md)：每次重放中的每个内核都按一次单独的启动计时。含条件节点或文件承载容量区间的 graph 会被拒绝。
- [Hybrid](docs/reference/hybrid.md) 可指定交给 MQSim 的计时请求比例。[FAST Capacity](docs/reference/capacity-fast.md) 在 GPU 上处理满足条件的只读文件映射命中。
- [TMA](docs/reference/tma.md) 支持在一个 CTA 内让分块读取与独立计算重叠。原生屏障和模拟服务都完成后，使用数据的线程才能继续。
- [HBF Pool](docs/perf/shared-hbf-pool.md) 支持不同主机上的 GPU 通过 SSH 共用一条按需读取队列。每块 GPU 保留独立缓存。同一台主机上的多个进程可以通过一个文件（`HBFSIM_SHARED_POOL`）共享池的链路。
- [超出显存的模型](docs/reference/capacity-resident.md)：调用方能指出内核将读取哪些页时（例如被路由到的专家），任意大小的文件都可以通过一组数量有限的 GPU 页框读取。
- [Hybrid 与 Comprehensive](docs/reference/hybrid.md#merge-repeated-pages-of-a-launch) 可以用 `HBFSIM_COMPREHENSIVE_MERGE=launch_page` 合并一次启动内对同一页的重复读取。FAST 运行不启动 MQSim 引擎。
- [SASS 工具](scripts/sass_workflow.py) 按原始启动参数布局恢复实际调用的内核，在 GPU 上核对输出后再绑定。详见[恢复指南](docs/reference/sass-recovery.md)。
- 独立的 [HBF-IR 原型](tools/hbfir/README.md) 可为 PTX 和 AMDGPU LLVM IR 插桩。AMD 端只验证了编译和反汇编。

<details>
<summary>v1.0 的测量记录与适用范围</summary>

## v1.0 新增内容

以下数字都是在 NVIDIA RTX PRO 6000 Blackwell、CUDA 13.0 上测得。这份列表描述的是 v1.0。现在 FAST 默认在内核里等待，HBM 缓存后面的池也不再使用 helper 路径。

- 新的默认快速路径:运行指定 a2/a3 架构配置时默认启用。每条被插桩的读取都做一次内联检查,记录一次启动中每个 4 KiB 页的首次访问,并在 kernel 末尾以 GPU 端等待的形式施加这次启动的 HBF 延迟。输出与原生运行逐位相同。旧的 helper 路径仍可用 `HBFSIM_FAST_IMPL=helper` 选择,新路径不建模的配置(HBM 缓存、flash/无池、关闭过滤、多个池)仍走 helper 路径。
- Qwen3-30B,注册全部 48 层的专家权重,a3 配置,开插桩、不注入等待:生成时间 0.1493 s,原生 0.0893 s(2 个输入 + 2 个输出 token);0.5477 s,原生 0.3413 s(32+8)。上一个公开版本同样两次运行耗时 2.944 s 与 10.081 s。
- 单个 vLLM Triton fused_moe kernel(Qwen3-30B 专家形状,M = 2/32/256)开插桩、不注入等待时为原生的 1.03-1.56 倍,上一个版本是 155-643 倍。
- 注入的延迟与模型一致:读延迟设为 2 ms 时,增加的 kernel 时间等于建模延迟(例如 4.0008 ms 对 4 ms,19.9997 ms 对 20 ms);池带宽设为 4.096 GB/s 时,增加的时间等于页数 x 1 us,误差在 0.001 ms 以内。
- helper 路径修正:请求计数先把一个 warp 的各 lane 按页归组再计数。上一个版本每个 lane 记一个请求,开启请求计数时建模时间最多多算 32 倍;早期版本在开启请求计数时得到的结果应重跑。
- 每次启动的主机侧时间中位数从 130.6 us 降到 3.0 us。
- 放置建模:架构池(HBF 与 NVMe 设备类,带延迟与带宽;链路带往返时间与带宽;HBM 作为 HBF 页的缓存),`configs/profiles/arch` 下的架构配置 a0-a4 与 NVMe 基线,以及测试脚本 `scripts/eval/arch`。
- 为不带 PTX 的模块恢复 PTX(SASS-to-PTX):lifter 位于 `sass/lifter`(CMake 选项 `HBFSIM_ENABLE_SASS_LIFTER`,默认 OFF),离线工具 `tools/sass_runtime`,首次启动时通过 bpftime 补丁 0006 与 `scripts/sass_workflow.py` 绑定。恢复出的 kernel 要在 GPU 上与原 kernel 输出一致才会被使用。大型厂商库 kernel 只覆盖了一部分。
- 其余新增:用 `hbfsim_get_wait_stats` 读取等待计数,以及零注入对照模式(`HBFSIM_HBF_WAIT_MODE=zero_injected`);主机接口 `hbfsim_prefetch_async(ptr, bytes, stream)`;热观察接口与默认降额策略(`HBFSIM_ENABLE_THERMAL`,只作用于 reference/MQSim 路径,默认参数未标定)。
- 构建:干净检出在 GCC 15 + CUDA 13.0 下无需额外参数即可构建(`scripts/ci/check_clean_build.sh`)。bpftime 补丁系列(0002-0007)在 CUDA 13.0 与 LLVM 20 下可构建。MQSim 的 GC 进度修正与编程开销结转默认开启,关闭 `HBFSIM_FIX_MQSIM_GC_PROGRESS` 与 `HBFSIM_FIX_CAPACITY_PROGRAM_CARRY` 可复现旧结果。CPU 测试全部通过:不带 CUDA 的配置(CI 跑的这一种)有 99 个测试,CI 运行其中 96 个测试(排除 `vmem_tuning`、`run_with_bpftime` 与 `context_lifecycle`);完整配置有 130 个,加上 `-DHBFSIM_ENABLE_TIMING_FUTURES=ON` 是 142 个(其中 3 个 GPU 测试在没有 GPU 时跳过)。

v1.0 已知限制:

- 模型层面的短请求,墙上时间受主机侧工作限制,20 us 的延迟与主机工作重叠。
- v1.0 在启动时拒绝 TMA 内核。当前的[分块读取路径](docs/reference/tma.md)已支持 CTA 内的单次传输。
- v1.0 曾把七个等待统计用例标为预期失败。当前 `wait_stats_synthetic` 运行全部用例，分别检查单个 warp 的累计等待和内核运行时间。
- 本版本未测试 OLMoE 规模与 CUDA graph 捕获。

</details>

<a id="question"></a>
## 为什么是 HBFSim？设计目标是什么？

内存墙问题在 LLM 推理阶段越来越严重。LLM 服务受限制于 HBM 有限的容量和高昂的价格。因此工业界寄希望于 HBF。系统设计者需要评估 HBM 与 HBF 之间的组织架构，决定把哪些数据放进 HBF。传统的模拟器方法给不出答案：

| 现有方法 | 执行真实负载 | 跑在真实硬件上 | 建模介质 | 建模温度 | 为什么不够 |
|---|:---:|:---:|:---:|:---:|---|
| 固定 trace 回放 | ✗ | ✗ | ✓ | ✗ | 换一种 HBF 配置可能改变 KV 分配、数据迁移和 kernel 调用，原配置下的 trace 不包含这些变化，重新采集要花大量时间。 |
| 全 GPU 周期级模拟 | ✓ | ✗ | ✓ | ✗ | 模拟开销不可接受：Accel-Sim 单线程模拟 lavaMD 要[超过 5 天](#methodology)。 |
| CPU / NVMe 拦截 | ✓ | ✓ | ✓ | ✗ | 拦截点不在 GPU 封装内访存路径上。 |
| 厂商参数表 | ✗ | ✗ | ✗ | ✗ | HBF 的时序参数尚未公布，规范把它们都留给了各厂商的产品数据表。 |
| HBFSim | ✓ | ✓ | ✓ | ✓ | — |

HBFSim 的设计目标有下面五条：

**1. 保留 GPU 上访存与计算的重叠**

内核发出读请求后，还能用已有的数据继续计算。HBFSim 记录所请求页面的就绪时间。执行到第一条使用这份数据的指令时，warp 只需等待剩余的时间。GPU 仍按原来的方式调度其他 warp。

HBFSim 检查插桩处的访问地址是否落在已注册的 HBF 区间内。对于支持的 [TMA 分块读取](docs/reference/tma.md)，首次从共享内存读取这批数据的指令要等 GPU 复制和模拟的 HBF 读取都完成。

**2. 让只提供机器码的库函数也能参与模拟**

有些库只提供 GPU 机器码（SASS），没有可供 HBFSim 改写的中间代码（PTX）。可选的 [SASS 恢复工具](docs/reference/sass-recovery.md)把支持的内核从 SASS 转回 PTX，在 GPU 上用相同输入运行原内核和恢复后的内核，默认逐字节比对输出。测试用例可以为指定的 BF16 输出[允许一个末位单位的误差](docs/reference/sass-recovery.md#admission-test)。HBFSim 只在验证通过的启动配置下使用恢复后的内核。两类内核共用同一套 PTX 插桩代码。

**3. 降低模拟开销**

真实 GPU 直接运行负载。Fast 在 GPU 上计算页面就绪时间，省去每次请求与主机之间的往返。Comprehensive 把每个请求交给主机上的 MQSim。[Hybrid](docs/reference/hybrid.md) 按设定比例把部分请求交给 MQSim，其余请求由 GPU 处理。

> **旧版 README 对不同负载的估算**
>
> HBFSim 的模拟速度约是基于 GPGPU-Sim 的 HBF 模拟的 **4,650 倍**。
>
> 这个估值可由两个相对各自原生运行的耗时倍数相除得到。[16 线程 Accel-Sim 模拟 lavaMD](#methodology) 的耗时是原生的 766,423 倍，[HBFSim 参考路径运行 Qwen3-30B](docs/proofs/2026-08-11-vllm-exact-live-delay.md) 是 164.70 倍。前者未模拟 HBF，后者只把一个权重张量的前 16 KiB 注册为 HBF。

**4. 改配置就能比较不同 HBF 架构，不用重录 trace**

用同一个负载比较[不同的放置方式](docs/reference/placements.md)。选择 `--placement daisy-chain` 时，HBM 缓存 HBF 页面。改用 `--placement side-by-side` 时，HBM 和 HBF 分别存放不同的权重。每次实验都在 GPU 上重新执行内核。等待数据的 warp 变了，后续请求的发出顺序也可能随之改变。

**5. 回答具体的设计问题**

HBFSim 用来在真实 LLM 负载上评估各种问题，例如：

- **HBM 与 HBF 的容量划分**。可以比较[五种放置方式](docs/reference/placements.md)，调整 HBM 中的数据占比。前四种把 HBF 放在封装内，HBF Pool 则模拟多个客户端共享的外部存储池。
- **数据放置**：权重、不同生命周期的 KV cache，哪些放到 HBM 上，哪些放到 HBF 上。
- **多个 HBF 堆栈共用一条链路。** 一个 GPU 从多个堆栈读取数据时，把页面分散到更多堆栈能提高吞吐量吗？链路带宽何时会成为瓶颈？可选的 [UCIe 后端](docs/ucie/README.md)模拟共享链路上的传输，每个堆栈由一个独立的 MQSim 进程处理读请求。
- **专家预取。** MoE 路由器需要提前多久预测出下一个专家，才能隐藏权重读取延迟？对于带有模拟 HBM 缓存的存储池，[预取操作](include/hbfsim/prefetch.h)会预留带宽并记录每页的就绪时间。随后读取该页时，只需等待尚未完成的那部分传输。
- **温度带来的降速**：芯片内部晶体管所在处的温度，比封装表面的温度高。
  - NAND 温度越高，数据保持期限越短，需要更频繁地刷新，而刷新也要占用带宽。
  - 模拟器如果不建模温度，报出的就是一个不随时间变化的速率，会高估 HBF 在长时间运行中的可持续服务速率。
  - 温度怎样让 HBF 变慢，见 [HBF 简介](#hbf-intro)。

<a id="features"></a>
## 主要特性

- **自动改写 PTX，无需手工修改 kernel**：HBFSim 使用 eBPF 拦截 GPU 执行路径，自动改写受支持的 PTX global load/store，不需要逐个手工修改 CUDA kernel。
- **闭源 kernel 的 SASS→PTX 恢复（可选）**：缺少 PTX 的预编译内核通过准入检查后，也可以进入同一套插桩流程。 [编译 PTX、内嵌 SASS 或混合 fatbin](tools/sass_runtime/README.md#compile-a-ptx-or-mixed-kernel)。
- **按地址注册，只给 HBF 地址计时**：应用通过 [C API](include/hbfsim/api.h) 注册 HBF 地址范围；未注册的地址保持原生访存路径，不注入 HBF 延迟。
- **Timing-only 与 Capacity 两种模式**：Timing-only 模式下数据留在 GPU 显存中，只对已注册访问注入模拟延迟。Capacity 模式用文件承载逻辑数据，GPU 显存中的有界 page cache 保存常驻页面，让超出物理显存的逻辑容量也能运行；已在显存为 98 GB 的 GPU 上验证 110 GiB 逻辑地址范围的稀疏访问。
- **两种时序后端**：`reference` 把请求交给在线 MQSim，使用详细介质服务模型；`fast` 根据所选 profile 在 GPU 本地计算时序，避免逐请求的主机往返；另有结合两者的 `hybrid` 模式。
- **一个 GPU 连接多个 HBF device（UCIe，可选）**：建模 AXI 读传输、跨 HBF device 的 page 条带化与请求合并，每个 HBF device 对应一个 MQSim worker；通过 `HBFSIM_ENABLE_UCIE=ON` 启用。
- **热学与可靠性（可选）**：把结温、服务策略、数据保持期限与刷新连接起来。
- **启动前的覆盖检查**：coverage gate 在每次 kernel 启动前检查该次执行是否处于可建模范围；Capacity 地址可能进入无法证明安全的代码时，拒绝 kernel 启动。
- **建模时间与墙上时间分开报告**：介质基准与 CUDA 微基准分别输出建模的器件时间和墙上时间，不把模拟器自身的开销算成 HBF 延迟。
- **CUDA graph** 让 vLLM 一次启动就能重放一个解码步。使用 Fast 计时时，给 `adapters/vllm/run_timing.sh` 加上 [`--cuda-graphs`](adapters/vllm/README.md#decode-with-cuda-graphs)。预填充仍按 eager 模式运行。
- **接入真实推理框架**：提供 vLLM 与 llama.cpp 适配器。

<a id="quickstart"></a>
## 快速开始

在[已装好依赖的 GPU 机器](docs/perf/deploy.md)上，可以一键编译并验证一种放置，也可以指定本地模型，逐一比对五种放置生成的 token。第一条命令列出全部可选名称，无需 GPU。

```bash
python3 scripts/placement.py --list
./scripts/deploy.sh --placement daisy-chain
./scripts/deploy.sh --qwen /models/Qwen3-30B-A3B
```

研究中记录下来的环境配置见 [RTX 5090 构建环境与完整构建命令](docs/build/rtx-5090-environment.md)。遇到构建或运行问题时，请使用[排错指南与问题报告表](docs/troubleshooting.md)。

HBFSim 需要原生 Linux、CMake 3.25 或更新版本、Ninja、支持 C++20 的编译器、OpenSSL 和 Python 3。CUDA 组件需要 CUDA 12.8 或更新版本；默认编译器是 GCC 15 的主机请用 CUDA 13.0，因为 nvcc 12.8 会报 "unsupported GNU version! gcc versions later than 14 are not supported" 并停止。介质模拟器和它的基准程序不需要 CUDA 就能构建，下面的命令用的就是这种配置。

```bash
git clone https://github.com/SlugLab/HBFSim.git
cd HBFSim

HBFSIM_ENABLE_CUDA=OFF HBFSIM_ENABLE_MQSIM=ON ./scripts/bootstrap.sh
cmake --build build -j"$(nproc)"
ctest --test-dir build --output-on-failure
```

### 示例运行

介质基准不需要 GPU 就能运行。介质基准用确定性的顺序请求驱动在线 MQSim 参考模型，并输出一份 JSON 文档：

```console
$ ./build/hbf_mqsim_bench --profile configs/profiles/nominal.json \
    --requests 1024 --bytes 16384 --operation read --arrival-gap-ns 0
{
  "effective_profile": {
    "aggregate_bandwidth_bytes_per_s": 512000000000,
    "blocks_per_plane": 16,
    "capacity_bytes": 68719476736,
    "channels": 32,
    "hbm_cache_bytes": 67108864,
    "nand_technology": "SLC",
    "plane_allocation_scheme": "CWDP",
    "program_latency_ns": 100000,
    "read_latency_ns": 10000
  },
  "engine": "mqsim-hbf-media-only",
  "latency_ns": { "average": 170115, "p50": 164960, "p99": 329920 },
  "modeled_bandwidth_bytes_per_s": 50852376333.65665,
  "requests": { "completed": 1024, "submitted": 1024 },
  "simulator_requests_per_s": 6557.51045857279,
  "timing_ns": { "modeled": 329920, "wall": 156156823 }
}
```

`timing_ns.modeled` 是 HBFSim 算出的器件时间；`timing_ns.wall` 是这次计算本身花了多长时间。HBFSim 在所有地方都把这两个时间分开报告，因为模拟器可能功能正确，自身开销却超过所建模的延迟。

测试结果、CI 跳过的测试、CPU 构建报错与介质基准的有效容量，见 [CPU 构建与测试说明](docs/build/cpu-build-and-tests.md)。

<a id="hbf-intro"></a>
## HBF 简介

HBF 把 NAND flash 堆叠在加速器封装内，位于 HBM 之下、SSD 之上。按 [v0.7.0 规范](docs/HBF_OCP/ocp2026-hbf-architecture-specification-v0-7-0.pdf)第 3 章，HBF 的容量是 HBM 的 8 到 16 倍，读带宽与 HBM 相同；规范第 4.1 节与表 4 给出的单个 HBF device 的容量示例是 **512 GiB**（一个 HBF device 内堆叠 16 层 NAND die，即 16-Hi），最高速度档单个 HBF device 的用户带宽是 **3.072 TB/s**。HBF 目前还买不到：SanDisk 计划在 2027 年送出首批 HBF 推理产品的样品（据 [StorageReview 对 SanDisk 2026 年 8 月投资者日的报道](https://www.storagereview.com/news/sandisk-tapes-out-its-first-hbf-memory-die-targets-2027-for-inference-product-samples)），SK hynix 在 FMS 2026 上展示的时间线则把 HBF 样品放在 2028 年初。

因为 NAND 对温度敏感，在 20 到 70 °C 之间，每升温 10 °C 就会让数据保存周期缩短到原来的约 1/4 到 1/3（这是我们按 [HeatWatch](https://www.cs.cmu.edu/~yixinluo/index_files/heatwatch_hpca18.pdf) 在 3D NAND 上测得的激活能 1.04 eV、用 Arrhenius 公式推算的结果）。发热会让 HBF 无法持续达到峰值速度，产生严重的热节流问题：规范定义了 thermal throttling，结温达到阈值后，器件降低功耗，读写变慢，严重时暂停操作。规范还规定，通电时在 85 °C 下保证数据保持 24 小时，一般每 24 到 48 小时要刷新一次（第 9 章与第 11.5 节）。HBF device 与 GPU、HBM 同在一个封装里；一个 GPU 连接多个 HBF device 时，GPU、相邻的 HBM 与相邻的 HBF device 发出的热都会抬高每个 HBF device 的温度。GPU 自身的热状态也会改变性能：我们在同一块 GPU 上实测单独运行的同一个 BF16 8192x8192 矩阵乘，GPU 冷态时为 379.117 TFLOP/s，GPU 热态时为 348.427 TFLOP/s，低 8.10%；这个降幅来自 GPU 计算芯片自身降频，不是 HBF 的速率（[实验记录](docs/proofs/2026-08-10-live-gpu-cd8p-thermal.md)）。

业界对 HBF 的评估结论并不一致，而且各方的结论都来自自己的测试或模型：SanDisk 2025 年 7 月的 HBF 事实页标明其数字来自内部测试与模拟；SK hynix 研究者的 [H³ 论文](https://doi.org/10.1109/LCA.2026.3660969)使用内部模拟器；三位 Micron 研究者在 HotInfra '26 研讨会上的[论文](https://hotinfra.org/2026/papers/hotinfra26-final83.pdf)使用 roofline 解析模型，作者声明该论文不一定代表 Micron 的官方立场；Oxmiq Labs 在 Hot Chips 2026 上使用机架级模拟（[ServeTheHome 报道](https://www.servethehome.com/oxmiq-labs-hbf-in-ai-compute-at-hot-chips-2026/)）。HBM 与 HBF 各配多少容量、哪些张量放进 HBF，这类设计决策等不到器件上市。

<a id="architecture"></a>
## 总体架构

<div align="center">
  <img src="docs/assets/hbfsim-architecture.png" alt="原生 PTX 和从 SASS 恢复的 PTX 共用插桩流程。真实 GPU 执行内核，放置模型和时序模型决定页面何时就绪。" width="1100">
</div>

虚线上方是真实运行的主机和 GPU，下方是 HBF 模型。蓝色箭头表示实际传输的页面数据。Capacity 模式下，缺页时主机从后备文件读取页面，填入显存中的页框。Timing-only 模式下，数据保留在原处，模型向内核返回页面就绪时间。[查看矢量图](docs/assets/hbfsim-architecture.svg)。

<a id="methodology"></a>
## 为什么不能沿用传统评估方法

**评估 HBF，不能只给现有 GPU 模型换一组内存参数，也不能拿一条固定 trace 代替改变容量配置后的真实执行。** 我们要回答的是：换一种 HBM–HBF 配置后，同一个推理系统会怎样运行，而不只是同一串请求在另一个介质模型里需要多久。

### 固定 trace 回放，无法自行产生新配置下的执行行为

对于 HBF 目前的架构，与 HBM 的组织关系等都并无定论，这些参数可能改变 LLM 的 KV 分配、数据迁移和 kernel 调用。trace 模拟器无法灵活地模拟不同 HBF 架构。这是因为原配置下录制的 trace 不会自动出现新配置需要执行的指令，也不会自动删除不再需要的迁移。**把同一条 trace 换参数后重新回放，无法等价于重新运行一次采用新容量配置的系统。** trace 模拟器必须花大量时间来重新采集、扩展 trace 或增加反馈机制，同时 trace 回放本身也有很大的开销。这让 trace 模拟器无法快速模拟 HBF 下不同架构选择。

### 全 GPU 周期级模拟，把计算也变成了评估瓶颈

完整 GPU 微架构模拟带来的开销不可接受。以 [GPGPU-Sim](https://doi.org/10.1109/ISPASS.2009.4919648) 与 [Accel-Sim](https://doi.org/10.1109/ISCA45697.2020.00047) 这两个周期级 GPU 模拟器为例，下表列出相关论文报告的模拟速度，数据取自[我们的论文](https://arxiv.org/abs/2609.09800)动机一节的表格：

| 模拟器与设置 | 指标 | 数值 |
|---|---|---:|
| Accel-Sim 模拟 lavaMD，单线程 | 墙上时间 | 超过 5 天 |
| Accel-Sim 模拟 lavaMD，单线程 | 比真实硬件慢的倍数 | 10,748,031 倍 |
| Accel-Sim 模拟 lavaMD，16 线程 | 比真实硬件慢的倍数 | 766,423 倍 |
| Accel-Sim，trace 模式 | 每秒模拟的 warp 指令数 | 12,500 |
| Accel-Sim，execution 模式 | 每秒模拟的 warp 指令数 | 6,000 |
| GPGPU-Sim 3.x | 每秒模拟的 warp 指令数 | 3,000 |
| Accel-Sim 2.0 | 每秒模拟的 warp 指令数 | 27,500 |

lavaMD 是一个 GPU 基准程序；lavaMD 的三行数据出自 Huerta 与 González 的论文 [Parallelizing a Modern GPU Simulator](https://arxiv.org/abs/2502.14691)。按每秒模拟的 warp 指令数，表中最快的是 Accel-Sim 2.0，也只有 27,500 条。

周期级模拟的执行成本限制了生产规模模型、长时间运行和多维参数扫描；抽取一个 Transformer block 再外推，也不能直接替代容量变化后的端到端执行。[Accel-Sim 2.0](https://arxiv.org/abs/2608.22602)

### CPU 或 NVMe 拦截点，不在 HBF 的访问路径上

主机页表、CPU 性能计数器和 NVMe 队列，是相应系统中有效的拦截位置，但 **GPU 发出的封装内 HBF load/store 不经过这些位置**。不能把主机侧一次 I/O 的等待时间直接搬到 GPU 访存上，就认为已经模拟了 HBF。HBFSim 将受支持的访问接入点放在 GPU kernel 内部。[PTX 插桩设计](docs/skills/02-ptx-instrumentation.md)

<div align="center">
  <img src="docs/assets/hbfsim-comparison.png" alt="三种评估路线对比：固定 trace 回放只为旧访问序列算出新时序；全 GPU 周期级模拟每次实验都要重新模拟整颗 GPU；HBFSim 在真实 GPU 上运行负载，只对实际发生的访问在线建模 HBF" width="900">
</div>

HBFSim 的选择是：**保留真实计算和正在发生的访问，只建模 HBF 对程序可见的影响。** 这不是用一个更简单的公式替代整个系统，而是把必须模拟的部分限制在 HBF，避免重新实现 GPU 执行。

<a id="mechanisms"></a>
## 核心机制

### 1. 注册与插桩：让 GPU 访问进入 HBF 模型

应用或适配器通过显式地址注册，指定哪些地址属于 HBF 地址段。未注册的地址保持原生访存语义，不注入 HBF 延迟；注册必须在相关 kernel 首次启动前完成。

HBFSim 使用派生自 **bpftime / eGPU** 的拦截路径，自动改写受支持的 PTX global load/store，无需逐个手工修改 CUDA kernel。PTX 是 NVIDIA 编译器生成的中间代码，之后仍由编译器后端生成 GPU 机器指令。对于缺少 PTX 的预编译 kernel，可选的 **SASS→PTX 恢复路径** 将选定 kernel 交回同一套插桩流程。

每次 kernel 启动前，**coverage gate** 检查该次执行是否处于可建模范围。它不仅记录“地址已经注册”，还区分访问是否真正经过了插桩路径。

| 访问与代码情况 | 处理方式 |
|---|---|
| 未注册的普通显存地址 | 保持原生访存路径 |
| 已注册地址，访问可被安全改写 | 进入相应的 HBF 建模路径 |
| Capacity 地址可能进入无法证明安全的代码 | 拒绝 kernel 启动 |
| Timing 地址进入无法证明安全的代码 | 默认允许执行，但记为 `opaque_unmodeled_timing`，不计入建模覆盖；`strict` 策略下拒绝启动 |

受支持的基础访问包括标量与向量 global load/store；未覆盖的原子操作和纹理访问会被报告。详见 [PTX 插桩](docs/skills/02-ptx-instrumentation.md)、[CUDA 内存语义](docs/skills/03-cuda-memory-semantics.md)和 [SASS 恢复](tools/sass_runtime/README.md)。

### 2. GPU 执行与等待：不能把可隐藏的延迟全部变成停顿

真实 GPU 发出 load 后，可以继续执行不依赖该结果的指令，直到消费者需要数据时才等待。若在 load 发射点同步等完整段模拟延迟，就会阻止这些独立指令提前执行，改变原本的计算与访存重叠。

在全部五种放置中，默认快速路径记录每个页的预计就绪时间，内核在首次需要该页数据的位置于 GPU 上等待。假设一次 HBF 读取需要 10 µs，独立计算已用掉 4 µs，首次使用时还差 6 µs。当前 warp 在内核里等满这 6 µs，其他 warp 继续执行。设置 `HBFSIM_FAST_CONSUME=slack` 可改用旧方法：在首次使用时计算剩余停顿，在内核退出时结算。`cp.async` 分组和逐次访存路径见[计时指南](docs/perf/fast-timing-modes.md)。

另有一条使用 device future 的实验路径，需要 `HBFSIM_ENABLE_TIMING_FUTURES=ON`、CUDA 13 和 `sm_120`。详见[实现说明](docs/52-main-gpu-thermal-integration/README.md)。

### 3. 显存与容量服务：分开研究“更慢的内存”和“更大的内存”

| 模式 | 数据实际放在哪里 | 适合研究什么 |
|---|---|---|
| **Timing-only** | 数据留在真实 GPU 显存中，对已注册访问注入模拟延迟 | 延迟、带宽与争用敏感性 |
| **Capacity** | 文件承载逻辑数据，GPU 显存中的有界 page cache 保存常驻页面 | 超出物理显存的逻辑容量、分页与 cache 行为 |

同一上下文的文件映射共用容量有限的 HBM 页缓存。未命中时，主机从文件读取缺失的页。参考路径淘汰脏页时还会写回文件，并计入介质编程时间。详见[淘汰和写入限制](docs/51-defect-review-and-fixes.md)。早期的 110 GiB 稀疏访问验证没有触发淘汰。

使用 [FAST Capacity](docs/reference/capacity-fast.md) 时，在改写 PTX 前设置 `HBFSIM_CAPACITY=1` 和 `HBFSIM_FAST_PROFILE`。settle 模块在 GPU 上完成命中页的地址转换。文件须只读映射，存储池不能启用模拟 HBM 缓存或交织，也不能启用容量写入义务跟踪（`HBFSIM_CAPACITY_PROGRAM_OBLIGATIONS`）。跨流读取可能暂时占用额外页框。请按并发读取的工作集预留空间。settle 模块拒绝读写映射。逐次访存路径把容量请求交给 MQSim 服务。

对于带模拟 HBM 缓存的计时区间，[`hbfsim_prefetch_async`](include/hbfsim/prefetch.h) 在未命中时预留带宽并记录填充完成时间。后续按需读取只等剩余时间。预取不会填充 Capacity 页框，也不占用共享的按需读取队列。离线敏感性模型由 `HBFSIM_ENABLE_EVAL_TOOLS` 单独控制。

### 4. 时序后端：详细参考路径与 GPU 本地快速路径

HBFSim 将 **MQSim 用作 flash 介质模型，而不是 SSD 主机软件栈模型**，并提供三种时序模式。

| 时序模式 | 工作方式 |
|---|---|
| `reference` | 请求交给在线 MQSim，使用详细介质服务模型 |
| `fast` | 根据所选 profile，在 GPU 本地计算时序，避免逐请求的主机往返 |
| `hybrid` | 按比例把计时请求送入 Comprehensive（MQSim），其余请求由 GPU 上的 Fast 辅助函数处理 |

在 vLLM 启动参数中加入 `--placement h --hbf-timing-model hybrid --comprehensive-ratio 0.1`，warp 合并后的计时请求每十个有一个交给 MQSim。种子和请求计数见 [Hybrid 使用说明](docs/reference/hybrid.md)。

FAST 的合成配置用于假设参数扫描，`cd8p-vmem-p50` 则采用实测软件路径的标定曲线。详见[后端实验](docs/proofs/2026-08-11-hybrid-complete.md)。

可选的 **UCIe 多 HBF device 后端**（代码与配置中称 multistack）模拟一个 GPU 连接多个 HBF device 的情形，进一步建模 AXI 读传输、跨 HBF device 的 page 条带化、请求合并与独立服务上限，每个 HBF device 对应一个 MQSim worker。该路径通过 `HBFSIM_ENABLE_UCIE=ON` 启用。[UCIe 文档](docs/ucie/README.md) · [v0.1.1 发布说明](docs/releases/v0.1.1.md)

### 5. 热学与可靠性：让温度反馈到介质服务

可选的 **EQ3 模块**将结温、服务策略、数据保持期限与刷新连接起来。温度不只是报告末尾的一列：它会影响可持续服务速率，也会缩短数据保持期限；为保持数据而执行的刷新，又会增加读写流量与维护开销。

EQ3 模拟一个 GPU 连接多个存储器件时封装内的发热：[`configs/eq3_thermal/topologies/`](configs/eq3_thermal/topologies/) 下的四个拓扑配置都在一个 GPU 周围排布 8 个存储器件（HBM 或 HBF device），对应[设计目标第 4 条](#question)中的四种封装内架构，其中 HBF device 为 8-Hi（一个 HBF device 内堆叠 8 层 NAND die）或 16-Hi。这四个拓扑的参数都是假设值，热阻与热容是未经标定的测试取值。

EQ3 记录服务与维护相关统计，并在成功擦除时累加磨损计数；当前尚无用于输出 MTBF 的寿命模型。模块设计、启用方式与验证记录见 [EQ3 热学文档](docs/eq3_thermal/README.md)和[系统热学实验](experiments/eq3_system_thermal/README.md)。

### 6. 覆盖与报告：分清器件行为和模拟器开销

解释结果时，应区分**建模器件时间、主机服务时间、墙上时间和 HBFSim 自身开销**。建模器件时间描述所设 HBF 模型的服务；墙上时间还可能包含插桩、请求往返和主机处理，不能直接当成未来 HBF 硬件上的推理延迟。

介质基准与 CUDA 微基准已分别输出建模时间和墙上时间，覆盖日志记录哪些启动实际经过了建模。当前尚无统一拆分四类时间的报告，因此性能比较应连同所用路径、profile 和原始记录一起解读。[实验记录](docs/proofs/) · [评估方法](docs/eval/)

<a id="configuration"></a>
## 默认配置

默认构建提供地址注册、受支持 PTX 访存改写与覆盖检查、Timing / Capacity 两种模式，以及 MQSim 参考路径和 GPU 本地快速路径。以下选项用于控制额外组件；功能是否经过 GPU 验证，应结合对应模块文档判断。

| 选项 | 默认值 | 用途 |
|---|---|---|
| `HBFSIM_ENABLE_CUDA` | `ON` | CUDA 插桩与运行时组件 |
| `HBFSIM_ENABLE_MQSIM` | `ON` | MQSim 主机服务 |
| `HBFSIM_ENABLE_UCIE` | `OFF` | UCIe 多 HBF device 后端 |
| `HBFSIM_ENABLE_LLM_TESTS` | `OFF` | llama.cpp 与 vLLM 集成测试 |
| `HBFSIM_ENABLE_EVAL_TOOLS` | `OFF` | 离线评估、预取敏感性模型与回放工具 |
| `HBFSIM_ENABLE_TIMING_FUTURES` | `OFF` | 依赖点等待实验路径，要求 CUDA 13 与 `sm_120` |

选项的传递方式、全部[运行时选项](docs/reference/configuration-details.md#run-time-options)及其默认值、profile 与当前实现范围，见[配置细节](docs/reference/configuration-details.md)。

<a id="integration"></a>
## 接入应用

需要 Native Linux、CMake ≥ 3.25、Ninja、支持 C++20 的编译器、OpenSSL、Python 3 和 Git。GPU 组件需要 CUDA ≥ 12.8；特定实验路径的额外要求见[默认配置](#configuration)。完整环境配置见 [RTX 5090 构建文档](docs/build/rtx-5090-environment.md)。

### 构建 GPU 组件并接入应用

以下命令使用独立构建目录；将 CUDA 路径换为本机实际安装位置。

```bash
HBFSIM_BUILD_DIR="$PWD/build-gpu" \
HBFSIM_ENABLE_CUDA=ON \
HBFSIM_CUDA_ROOT=/usr/local/cuda-12.8 \
  ./scripts/bootstrap.sh

cmake --build build-gpu -j"$(nproc)"
```

独立的 device future 实验路径需要 CUDA 13 与 `sm_120`：在同一个构建目录上执行 `cmake -S . -B build-gpu -DHBFSIM_ENABLE_TIMING_FUTURES=ON` 重新配置后再构建。[`scripts/ci/check_clean_build.sh`](scripts/ci/check_clean_build.sh) 会在某个提交的全新克隆上依次运行快速开始、上面的构建和这个重新配置后的构建。

应用通过 [C API](include/hbfsim/api.h)注册需要建模的地址，例如将一段已分配显存注册为 Timing 区间：

```cpp
const hbfsim_range_options range{
    .mode = HBFSIM_RANGE_MODE_TIMING,
    .permissions = HBFSIM_RANGE_READ_WRITE,
    .cache_policy = HBFSIM_CACHE_POLICY_NONE,
    .stream_id = 0,
};
if (hbfsim_register_device(context, data, options.bytes,
                           &range) != HBFSIM_OK) {
    fail("hbfsim_register_device failed");
}
```

该片段取自 [CUDA 微基准](benchmarks/cuda/hbf_microbench.cu)。**注册地址和改写 kernel 是两步：只调用 C API 不会自动完成插桩。** 应通过 `scripts/run_with_bpftime.sh -- command [args ...]` 启动已完成注册的应用，并让 `HBFSIM_BUILD_DIR` 指向所用构建目录。

已有推理框架可以从对应适配器开始：[vLLM Timing](adapters/vllm/README.md)、[llama.cpp](adapters/llama_cpp/)；[vLLM Capacity](adapters/vllm_capacity/) 是离线容量 trace 回放工具，不加载 vLLM。模型与 SASS 研究路径的环境要求和命令保留在各自文档中，避免与基础构建混用。遇到问题参见[排错说明](docs/troubleshooting.md)。

<a id="examples"></a>
## 示例与验证

HBFSim 的公开验证覆盖真实推理框架接入、权重注册与消费者绑定、超显存逻辑容量、时序标定、快速路径和热行为。**下面列出代表性实验，而不是项目的全部测试或全部使用场景。** 更多运行记录见 [proofs](docs/proofs/)、[OLMoE 验证](docs/hbfsim-supported-weights/README.md)与[复现包](reproduction/)。

| 场景 | 代表性结果 | 记录 |
|---|---|---|
| **真实 vLLM 推理** | vLLM 0.15.1 服务 Qwen3-30B-A3B，注册区域内注入建模延迟，输出 token ID 与基线一致 | [vLLM 实验](docs/proofs/2026-08-11-vllm-exact-live-delay.md) |
| **OLMoE 权重接入** | 原生 PTX 路径注册 98 个受支持 storage；结合 SASS 恢复后注册全部 147 个去重权重 storage，并完成消费者绑定与固定请求验证 | [原生 PTX](docs/hbfsim-supported-weights/RESULTS.md) · [SASS 复现包](reproduction/sass-final147-20260926/README.md) |
| **超显存逻辑容量** | 110 GiB 逻辑地址范围、2 GiB GPU page cache，128 次稀疏访问全部完成，checksum 与基线一致 | [容量实验](docs/proofs/2026-08-11-hybrid-complete.md) |
| **时序标定** | 1、4、16、64、256、512 个连续 4 KiB page 的六个标定点精确匹配；属于拟合点一致性检查 | [标定实验](docs/proofs/2026-08-11-cd8p-vmem-tuning.md) |
| **模拟器快速路径** | 同一确定性 Qwen3-30B 用例，参考路径 44.469 s，快速路径 2.014352 s，墙上时间约缩短至 1/22，输出一致 | [路径对比](docs/proofs/2026-08-11-hybrid-complete.md) |
| **温度敏感性** | 同一 BF16 矩阵乘在冷机与热机状态下为 379.117 / 348.427 TFLOP/s，实测 GPU 计算吞吐下降 8.10% | [热行为实验](docs/proofs/2026-08-10-live-gpu-cd8p-thermal.md) |

结果应按对应实验范围使用：**快速路径加速比是两次模拟运行的墙上时间之比；110 GiB 是稀疏逻辑容量验证；温度实验测量的是 GPU 自身降频。** 三者均不是 HBF 器件的实测性能。

<details>
<summary>展开实验配置、覆盖范围与复现说明</summary>

**实验硬件。** 除 OLMoE 权重实验在 RTX 5090 上运行外，上表其余 GPU 结果来自 NVIDIA RTX PRO 6000 Blackwell Server Edition，driver 595.84。该卡的 GDDR7 在实验中承担所建模系统的 HBM 层角色，并非真实 HBM。[环境记录](docs/eval/capacity_qwen3_30b_a3b.md)

**vLLM。** 所列 Qwen3-30B 实验注册 `model.layers.0.mlp.experts.w13_weight` 的前 16,384 字节。2,304 次 `fused_moe_kernel` 启动中有 24 次建模启动，绑定了 4 个 Triton kernel 变体。这一实验验证指定区域的在线注入与输出一致性，不等同于全模型 HBF 时序覆盖。[记录](docs/proofs/2026-08-11-vllm-exact-live-delay.md)

**OLMoE。** 原生 PTX 路径注册 98 个 storage，共 13,091,213,312 字节；其余 49 个 storage 保持原生路径。SASS 路径注册全部 147 个去重 storage，共 13,838,323,712 字节，两次固定短请求均返回 `[[70, 13]]`。完整注册不表示短请求访问了每个字节或每个 expert，也不代表任意模型和 kernel 的通用覆盖。98-storage 完整实验尚未用重建组件全量复跑，重建组件已在 8-storage 代表用例中验证；final147 复现包尚未完成干净重建与跨机器 GPU 复现。[源码重建记录](docs/hbfsim-supported-weights/REBUILT_SOURCE_VALIDATION.md) · [final147 报告](reproduction/sass-final147-20260926/evidence-tree/rebuttal_20260921/sass-lifter-20260924/reports/final147-20260926-v1/REPORT.md)

**容量。** 110 GiB 逻辑范围运行在报告显存为 97,887 MiB 的 GPU 上；128 次访问的 checksum 为 `14245581564465502923`，不安全启动为 0。该实验没有物理读取整个 110 GiB，也没有经过淘汰路径。[记录](docs/proofs/2026-08-11-hybrid-complete.md)

**标定。** `cd8p-vmem-p50` 来自 Dell CD8P NVMe SSD 的 vmem 完整软件路径，包括 page fault 和驱动等开销；它不是 HBF 实测，也不是裸 NAND 延迟。六个断点全部参与拟合，留出点验证与同输入下的 fast/reference 一致性对照仍在[验证计划](TODO.md#validation)中。

**热行为。** 上表 -8.10% 来自冷热独占矩阵乘对照；另一组矩阵乘与 fio 并发实验得到 -3.72%，热学配置采用后者。两个数对应不同运行条件，不应相互替代。[相关记录](docs/proofs/2026-08-11-hybrid-complete.md)

**端到端性能。** 上表给出模拟器运行时间，未单独报告预填、解码或每个输出 token 的耗时。[评估范围](docs/eval/capacity_qwen3_30b_a3b.md)

</details>

<a id="roadmap"></a>
## 路线图

这里只保留影响使用和研究能力的功能里程碑；详细验收条件见 [TODO.md](TODO.md)。版本发布、文档整理和仓库维护记录见[发布说明](docs/releases/v0.1.1.md)。

### 已完成

- [x] **GPU 访存接入与容量层：** 显式地址注册、PTX 自动改写、启动覆盖检查，以及 Timing / Capacity 两种模式。
- [x] **在线介质建模：** MQSim 参考路径、GPU 本地快速路径和混合模式，以及可选 EQ3 热学与维护模块。
- [x] **推理框架与权重接入：** vLLM、llama.cpp 适配；OLMoE 原生 PTX 的 98-storage 验证与可选 SASS 路径的 147-storage 固定请求验证。
- [x] **多 HBF device 扩展：** UCIe 接口、独立 MQSim worker、页面条带化与请求合并。
- [x] **等待与兼容性改进：** 依赖点等待实验实现及 RTX 5090 语义检查，修复 PTX target 兼容与多组时序、插桩缺陷。

### 正在推进

- [ ] **修复写入与淘汰语义：** 按 4 KiB 编程单元建模写入，遵守顺序编程约束，修复 frame 生命周期竞争。
- [ ] **完善介质数据复用：** 引入 page buffer 与跨 warp 页面驻留过滤，避免将重复访问重复计为介质读取。
- [ ] **[扩展 UCIe 后端](TODO.md#modeling-stacks-links-and-topology)**，支持更多配置，比较不同堆栈数量下的容量和带宽。

<a id="documentation"></a>
## 文档与代码导航

| 目标 | 入口 |
|---|---|
| 构建、运行和排错 | [构建环境](docs/build/rtx-5090-environment.md) · [排错](docs/troubleshooting.md) |
| 理解内部实现 | [文档索引](docs/README.md) · [子系统阅读指南](docs/skills/) |
| 运行与复现实验 | [实验记录](docs/proofs/) · [评估 runbook](docs/eval/) · [复现包](reproduction/) |
| 使用扩展模块 | [UCIe / 多 HBF device](docs/ucie/README.md) · [EQ3](docs/eq3_thermal/README.md) · [SASS 恢复](tools/sass_runtime/README.md) |
| 查看计划和版本 | [TODO](TODO.md) · [v1.1](docs/releases/v1.1.0.md) · [v1.0.0](docs/releases/v1.0.0.md) · [v0.1.1](docs/releases/v0.1.1.md) |

历史文档、日志与输入示例使用路径归一化的公开副本，填写路径和校验副本的方法见 [PUBLIC_COPY_NOTICE.md](PUBLIC_COPY_NOTICE.md)。

<details>
<summary>仓库结构</summary>

```text
HBFSim/
├── src/             # CUDA 运行时、PTX pass、容量服务、时序与热学模型
├── include/hbfsim/  # 公共 C API 与主机 / 设备接口
├── adapters/        # vLLM 与 llama.cpp 适配器、离线容量 trace 回放
├── benchmarks/      # CUDA、MQSim、UCIe 与离线评估基准
├── configs/         # Profile、热学配置、扫描参数与 JSON Schema
├── scripts/         # 构建、运行入口、评估与标定工具
├── tests/           # CPU / GPU 测试与 PTX fixture
├── tools/           # SASS 恢复、原生 PTX 复现与热学工具
├── experiments/     # EQ3 系统热学、速率与维护实验
├── reproduction/    # 固定实验复现包与验收记录
├── third_party/     # 固定版本的 bpftime 与 MQSim
├── patches/         # 外部依赖补丁
├── cmake/           # 依赖构建、版本固定与 PTX 嵌入
└── docs/            # 设计、实验、规范、构建与排错文档
```

`paper/` 与构建、测试无关；bootstrap 仅初始化 bpftime 与 MQSim 两个构建依赖。

</details>

<a id="citation"></a>
## 论文与引用

[HBFSim: Fast and Faithful Simulation of High-Bandwidth Flash Under Real GPU Execution](https://arxiv.org/abs/2609.09800)

```bibtex
@article{hu2026hbfsim,
  title   = {HBFSim: Fast and Faithful Simulation of High-Bandwidth Flash Under Real GPU Execution},
  author  = {Hu, Yanpeng and Yang, Yiwei and Zhu, Yuanwu and Zheng, Yusheng and Quinn, Andi and Zhang, Wei},
  journal = {arXiv preprint arXiv:2609.09800},
  year    = {2026}
}
```

仓库同时提供 [CITATION.cff](CITATION.cff)，可通过 GitHub 的 “Cite this repository” 获取引用。

<a id="contributing"></a>
## 参与贡献

贡献指南见 [CONTRIBUTING.md](CONTRIBUTING.md)。提交性能或正确性结果时，请同时提供可复现命令、环境、profile、覆盖记录和原始输出，并明确数字对应建模时间还是墙上时间。

使用问题可在 [Q&A](https://github.com/SlugLab/HBFSim/discussions/new?category=q-a)讨论；缺陷报告使用 [Issue 模板](https://github.com/SlugLab/HBFSim/issues/new?template=bug_report.yml)，代码贡献使用 [PR 模板](.github/pull_request_template.md)。参与者请遵守[行为准则](CODE_OF_CONDUCT.md)。

<a id="acknowledgements"></a>
## 许可证与致谢

HBFSim 采用 [Apache License 2.0](LICENSE)。

感谢 **bpftime / eGPU** 提供 GPU 拦截与 PTX 插桩的基础，感谢 **ETH Zurich SAFARI Research Group 的 MQSim** 提供 flash 介质模型。bpftime 与 MQSim 作为固定版本依赖保留，分别遵循其上游许可证。

感谢 [hetGPU](https://github.com/vickiegpt/Concordia) 的贡献者提供 SASS→PTX 恢复管线，使选定的预编译 NVIDIA kernel 能够进入 HBFSim 的访存插桩流程。hetGPU 派生自 ZLUDA，采用 Apache-2.0 或 MIT 许可证。
