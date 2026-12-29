# computing-accelerating

**简体中文** · [English](README.en.md)

用于评估 NVIDIA GPU 和真武 PPU 的测试与诊断工具。可以在 Linux 主机上直接运行，也可以把测试导出为单个 Shell 脚本，提交到训练平台。独立的 [PyTorch 训练计量](#pytorch-训练计量)模块可以在训练过程中估算模型参数量和多模态 token 数。

拿到一台 8 卡 NVIDIA 机器时，先用 `01b` 比较各卡的算力和显存带宽，再用 `02` 检查卡间通信。如果某张 RTX 5090 的算力偏低，用 `05` 对照同一时段的吞吐量、频率、温度和功耗。

## 快速开始

**NVIDIA GPU** · 准备一台至少有一张可见 GPU 的 Linux 主机。`python` 应指向已安装 CUDA 版 PyTorch 的 Python 3 环境。下面的命令使用第一张可见 GPU。

```sh
git clone --branch pre-master https://github.com/choresefree/computing-accelerating.git
cd computing-accelerating
sh examples/gpu-bench/01-tflops-1x1.sh
```

在标准输出中找到以 `GPU_BENCH` 开头、`test` 为 `single_gpu` 的 JSON 记录。先核对 `model` 和 `gpu`，再看 `fp32_TFLOPS`、`bf16_dense_TFLOPS` 和 `vram_copy_read_write_GB_s`。

**真武 PPU** · 在安装了 `ppu-smi` 和 [PyTorch for SAIL](https://github.com/t-head/pytorch-for-sail) 的 810E 环境中，从仓库根目录开始。先确认设备可见，再运行单卡训练测试。

```sh
ACCELERATOR=ppu sh examples/gpu-bench/06-device-check.sh
sh examples/gpu-bench/08-train-step.sh
```

样例 `06` 到 `10` 面向 GPU 和 PPU。已用模拟工具输出和 CPU 张量验证解析和计算逻辑，尚未在两类加速卡上实测。原有 `01` 到 `05` 按 NVIDIA 环境设计。

## 选择测试

规格按「节点数 × 每节点加速卡数」表示。以下命令均从仓库根目录执行，**每台主机只启动一次**。脚本会自行创建所需的进程。

| 编号 | 规格 | 测试内容 | 运行命令 |
| --- | --- | --- | --- |
| `01` | 1 × 1 | 单卡 FP32、稠密 BF16 和显存复制带宽 | `sh examples/gpu-bench/01-tflops-1x1.sh` |
| `01b` | 1 × 8 | 8 张卡分别运行单卡测试，比较卡间差异 | `sh examples/gpu-bench/01b-tflops-1x8.sh` |
| `02` | 1 × 8 | 机内 56 个方向逐对传输及 8 卡 AllReduce | `sh examples/gpu-bench/02-intra-1x8.sh` |
| `03` | 2 × 1 | 跨机双向传输，分方向计时，另测 2 卡 AllReduce | `sh examples/gpu-bench/03-inter-2x1.sh` |
| `04` | 2 × 8 | 跨机 16 卡 AllReduce | `sh examples/gpu-bench/04-allreduce-2x8.sh` |
| `05` | 1 × 8 | RTX 5090 逐卡短测、60 秒 BF16 持续负载与设备采样 | `python examples/gpu-bench/05-bf16-60s.py` |
| `06` | 1 × N | SMI 可见卡数、型号、驱动和显存 | `sh examples/gpu-bench/06-device-check.sh` |
| `07` | 1 × 1 | 主机到设备、设备到主机的带宽和回读校验 | `sh examples/gpu-bench/07-host-bandwidth.sh` |
| `08` | 1 × 1 | 合成训练步的吞吐量、P50/P95 耗时和显存峰值 | `sh examples/gpu-bench/08-train-step.sh` |
| `09` | 1 × N，N ≥ 2 | NCCL / PCCL 原生集合通信，需[指定工具和卡数](examples/gpu-bench/README.md#原生集合通信) | `sh examples/gpu-bench/09-collectives.sh` |
| `10` | 1 × 1 | 用 5 种数据模式校验本进程申请的 256 MiB 显存 | `sh examples/gpu-bench/10-memory-check.sh` |

- **通信测试**（`02`、`03`、`04`）需要 NCCL，并通过 `/proc/sys/kernel/random/boot_id` 检查进程的主机分布。`02` 还需要 Gloo。
- **双机测试**（`03`、`04`）在两台主机上设置相同的 `MASTER_ADDR` 和 `MASTER_PORT`，指向主节点上双方可达的地址和端口。主节点设 `NODE_RANK=0`，另一台设 `NODE_RANK=1`，然后分别运行同一条命令。
- **持续负载**（`05`）要求 CUDA 和 NVML 都恰好能看到同一组 8 张 RTX 5090，每卡空闲显存超过 2300 MiB。驱动需提供 `libcuda.so.1` 和 `libnvidia-ml.so.1`。60 秒仅指持续负载阶段，另需初始化和短测时间。
- **设备清点**（`06`）只需 Python 3 和 `nvidia-smi` 或 `ppu-smi`。可设 `DEVICE_COUNT` 核对预期数量。SMI 枚举范围可能大于训练进程可用的卡数。
- **单卡测试**（`07`、`08`、`10`）使用当前 PyTorch 的第一张可见卡。真武版也使用 `torch.cuda` 接口。`07` 默认使用可分页主机内存，可设 `HOST_MEMORY=pinned` 测试锁页内存。
- **原生通信**（`09`）需预先编译对应的 [nccl-tests](https://github.com/NVIDIA/nccl-tests) 或 [pccl-tests](https://github.com/t-head/pccl-tests)。例如在已分配两张 PPU 的主机上，设置 `COMM_BACKEND=pccl`、`DEVICE_COUNT=2`、`TESTS_BIN=/opt/pccl-tests/build`，并将它们导出为环境变量。可选 `COLLECTIVE=all_reduce`（默认）、`all_gather` 或 `reduce_scatter`。

## 在训练平台运行

如果平台只提供启动命令输入框，可以在本地导出脚本。导出只用 Python 标准库，无需 GPU。

```sh
python examples/gpu-bench/export.py 02 > /tmp/gpu-intra.sh
```

将生成的脚本全文粘贴到平台，或把文件复制到目标主机后运行 `sh /tmp/gpu-intra.sh`。脚本包含测试源码，目标环境仍需满足上面的硬件和依赖要求。将 `02` 换成表中任一编号即可导出对应测试。

## 解读结果

除 `05` 外，所有样例都输出带 `GPU_BENCH` 前缀的 JSON。`01`、`01b` 每个进程各输出一条结果，`02` 至 `04` 的通信测量结果由全局 rank 0 输出。

| 指标 | 如何比较 |
| --- | --- |
| `fp32_TFLOPS`、`bf16_dense_TFLOPS` | 8192 × 8192 稠密矩阵乘的实测吞吐量，关闭 TF32。PyTorch 报告不支持 BF16 时，短测的 BF16 值为 `null`。 |
| `vram_copy_read_write_GB_s` | 同卡复制 256 MiB，合计读取和写入的字节数。 |
| `one_way_GB_s` | 从 `src_rank` 到 `dst_rank` 的单向带宽。交换源和目标后可检查方向差异。 |
| `algbw_GB_s`、`busbw_GB_s` | AllReduce 算法带宽和按参与进程数折算的总线带宽。比较时保持消息大小、卡数和拓扑一致。 |
| `h2d_GB_s`、`d2h_GB_s` | 主机与设备之间两个方向的有效带宽。比较时保持 `host_memory` 一致。 |
| `samples_per_second`、`step_p95_ms` | 固定输入下两层全连接网络的训练吞吐和长尾耗时，不含数据加载。 |
| `mode`、`wrong` | 原生通信分别输出原地和非原地结果。数据错误或缺失会导致测试失败。 |
| `mismatched_words` | 各模式下读回不一致的 32 位字数。全零只说明本次抽检通过。 |

`05` 输出带 `BENCH60` 前缀的 JSON。先看各卡的 `summary`，再按 UUID 将 `mapping` 与 `device` 对齐，用 `perf` 和 `sample` 查看掉速时的设备状态。`done` 表示 8 个进程均已正常结束。对外分享日志前请移除主机名、设备 UUID、PCI 地址和网络信息。

## PyTorch 训练计量

[计量模块](metering/) 改编自 `computing-metering` 的 `graph/sitecustomize.py`（`3d2a904`）。默认关闭。用 [run.sh](examples/training-metering/run.sh) 包裹原启动命令即可启用，无需修改训练脚本。以下命令从仓库根目录运行，需要安装 PyTorch。

```sh
# 单进程 CPU 示例，预期 9 个参数、245 个 token
sh examples/training-metering/run.sh

# 双进程 CPU 示例，预期合计 9 个参数、490 个 token
sh examples/training-metering/run.sh python -m torch.distributed.run \
  --nnodes=1 --master-addr=127.0.0.1 --nproc-per-node=2 examples/training-metering/toy.py packed

# 将 python train.py 换成实际训练命令
sh examples/training-metering/run.sh python train.py
```

**训练平台只需分发一个 ZIP。** 在仓库根目录导出到新文件，将它放到每个训练进程可读的路径，再设置启动环境。下面假设各节点上的路径都是 `/tmp/accelerating-metering.zip`。

```sh
python examples/training-metering/export.py /tmp/accelerating-metering.zip

TRAIN_OBS_ENABLED=1 TRAIN_OBS_BACKEND=metering \
  PYTHONPATH="/tmp/accelerating-metering.zip${PYTHONPATH:+:$PYTHONPATH}" python train.py
```

启动器依赖 Python 自动导入 `sitecustomize`。如果环境已有同名模块，请保留原入口，把仓库根目录加到 `PYTHONPATH`，在原入口中执行 `import metering` 并调用 `metering.install()`。使用 `python -S` 会跳过自动加载。

**如何读日志**

- 进程 0 将 JSON 写到标准输出，默认前缀为 `[ACCELERATING-METERING]:`。已有采集器可用 `TRAIN_OBS_LOG_PREFIX` 指定期望的前缀。首次完成反向传播后尝试输出，此后由反向传播约每 60 秒触发一次，正常退出时输出 `final=true`。
- `total_params` 和 `trainable_params` 取自首次识别到的可训练模型。共享参数和数据并行副本只算一份，后续冻结或解冻不会更新这两个值。
- 只有参与已完成反向传播的前向计算才计入 `total`。`breakdown` 按 `text`、`vision`、`action` 和 `other` 拆分。每条记录是本次运行的累计值，**不要把各次快照相加**。
- 只把 `metering_status=estimated` 且 `final=true` 的记录用作本次运行的最终估算。`unsupported`、`incomplete` 或缺少最终记录表示结果不可用，不能按零处理。估算值不用于计费。

**适用范围**　探针在首次前向计算时临时跟踪 PyTorch 操作，适用于单线程 eager 模式下可识别的多模态输入。纯文本、编译执行和多模型训练不在支持范围。已用 PyTorch 2.8 在 CPU 上验证单进程及全进程组 DDP（Gloo）。一维 FSDP2、GPU 和 PPU 训练尚未实测。

## 测试代码来源

点击编号查看启动脚本，点击实现文件查看测试逻辑。内部原稿只列文件名。「仅供参考」的项目未被调用，也未引入其源码。

| 入口 | 本仓库实现 | 代码来源 | 外部工具与参考资料 |
| --- | --- | --- | --- |
| [`01`](examples/gpu-bench/01-tflops-1x1.sh) | [矩阵乘](benchmarks/performance/compute/matmul.py)、[显存复制](benchmarks/performance/memory/bandwidth.py) | 改编自训练平台的 `gpu_specifications.py` | 使用 [PyTorch](https://github.com/pytorch/pytorch) 的矩阵乘和张量复制接口 |
| [`01b`](examples/gpu-bench/01b-tflops-1x8.sh) | [逐卡执行器](benchmarks/runners/single_gpu.py) | 复用 `01` 从 `gpu_specifications.py` 改编的测试，每卡独立运行 | 使用 [torch.distributed.run](https://github.com/pytorch/pytorch/blob/main/torch/distributed/run.py) 启动 8 个进程 |
| [`02`](examples/gpu-bench/02-intra-1x8.sh) | [点对点传输](benchmarks/performance/communication/point_to_point.py)、[AllReduce](benchmarks/performance/communication/all_reduce.py) | 从机内通信脚本 `02-intra-1x8.sh` 拆分 | 调用 [torch.distributed](https://github.com/pytorch/pytorch/blob/main/torch/distributed/distributed_c10d.py)，用 Gloo 协调、NCCL 传输 |
| [`03`](examples/gpu-bench/03-inter-2x1.sh) | [点对点传输](benchmarks/performance/communication/point_to_point.py)、[AllReduce](benchmarks/performance/communication/all_reduce.py) | 从跨机通信脚本 `03-inter-2x1.sh` 拆分，与 `02` 共用计时逻辑 | 调用 [torch.distributed](https://github.com/pytorch/pytorch/blob/main/torch/distributed/distributed_c10d.py) 的 NCCL 后端 |
| [`04`](examples/gpu-bench/04-allreduce-2x8.sh) | [AllReduce](benchmarks/performance/communication/all_reduce.py) | 从双机 16 卡脚本 `04-allreduce-2x8.sh` 拆分 | 调用 [torch.distributed](https://github.com/pytorch/pytorch/blob/main/torch/distributed/distributed_c10d.py) 的 NCCL 后端 |
| [`05`](examples/gpu-bench/05-bf16-60s.py) | [持续负载](benchmarks/stability/stress/bf16.py)、[设备采样](diagnostics/gpu/telemetry.py) | 从 RTX 5090 复测脚本 `probe.py` 拆分，复用 `01` 的矩阵乘 | 调用 [NVIDIA NVML](https://docs.nvidia.com/deploy/nvml-api/latest/index.html) 采集设备状态 |
| [`06`](examples/gpu-bench/06-device-check.sh) | [设备清点](benchmarks/availability/smi.py) | 本仓库实现 CSV 解析和设备数量校验 | 调用 [nvidia-smi](https://docs.nvidia.com/deploy/nvidia-smi/index.html) 或 [ppu-smi](https://help.aliyun.com/zh/document_detail/2996754.html) |
| [`07`](examples/gpu-bench/07-host-bandwidth.sh) | [主机与设备传输](benchmarks/performance/memory/host.py) | 用 PyTorch 独立实现双向拷贝计时与回读校验 | 仅供参考 · [NVIDIA/nvbandwidth](https://github.com/NVIDIA/nvbandwidth) |
| [`08`](examples/gpu-bench/08-train-step.sh) | [合成训练步](benchmarks/performance/compute/train_step.py) | 用 PyTorch 独立实现两层全连接网络的训练循环 | 仅供参考 · [TorchBench](https://github.com/pytorch/benchmark) |
| [`09`](examples/gpu-bench/09-collectives.sh) | [集合通信适配](benchmarks/performance/communication/vendor.py) | 本仓库负责启动程序和校验报告，通信测试由上游工具执行 | 调用 [NVIDIA/nccl-tests](https://github.com/NVIDIA/nccl-tests) 或 [t-head/pccl-tests](https://github.com/t-head/pccl-tests) 编译出的 `*_perf` 程序 |
| [`10`](examples/gpu-bench/10-memory-check.sh) | [显存读写校验](benchmarks/availability/memory.py) | 用 PyTorch 独立实现 5 种数据模式的写入与比对 | 仅供参考 · [cuda_memtest](https://github.com/ComputationalRadiationPhysics/cuda_memtest) |

`02` 至 `04` 共用[通信执行器](benchmarks/performance/communication/__main__.py)，AllReduce 总线带宽换算参考 [NVIDIA 的带宽公式](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md#allreduce)。这三个样例无需安装 `nccl-tests`。

首次入库记录见 [`01` 至 `05`（含 `01b`）](https://github.com/choresefree/computing-accelerating/commit/b90991ccc8e25ecf7ec598631474ca5f63e40b82) 和 [`06` 至 `10`](https://github.com/choresefree/computing-accelerating/commit/3cd91948554c0baa3ea3e28924ec6035a3b6c759)。

## 目录导航

| 目录 | 内容 |
| --- | --- |
| [examples/gpu-bench](examples/gpu-bench/README.md) | 运行样例、单文件导出和训练平台参数 |
| [examples/training-metering](examples/training-metering/) | 训练启动器、CPU 示例和 ZIP 导出 |
| [metering](metering/) | PyTorch 探针、输入布局识别、token 统计和多进程汇总 |
| [benchmarks](benchmarks/README.md) | 性能、可用性和稳定性测试，计时方法与指标公式 |
| [diagnostics/gpu](diagnostics/gpu/telemetry.py) | NVML 采样字段和设备状态读取 |
| [common/devices](common/devices/) | CUDA 计时、精度设置和 NVIDIA 设备接口 |
