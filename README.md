# computing-accelerating

**简体中文** · [English](README.en.md)

用于评估 GPU 算力、显存带宽和多卡通信性能的测试与诊断工具。可以在 Linux 主机上直接运行，也可以把测试导出为单个 Shell 脚本，提交到训练平台。

拿到一台 8 卡机器时，先用 `01b` 比较各卡的算力和显存带宽，再用 `02` 检查卡间通信。如果某张 RTX 5090 的算力偏低，用 `05` 对照同一时段的吞吐量、频率、温度和功耗。

## 快速开始

准备一台至少有一张可见 NVIDIA GPU 的 Linux 主机。`python` 应指向已安装 CUDA 版 PyTorch 的 Python 3 环境。下面的命令使用第一张可见 GPU。

```sh
git clone --branch pre-master https://github.com/choresefree/computing-accelerating.git
cd computing-accelerating
sh examples/gpu-bench/01-tflops-1x1.sh
```

在标准输出中找到以 `GPU_BENCH` 开头、`test` 为 `single_gpu` 的 JSON 记录。先核对 `model` 和 `gpu`，再看 `fp32_TFLOPS`、`bf16_dense_TFLOPS` 和 `vram_copy_read_write_GB_s`。

## 选择测试

规格按「节点数 × 每节点 GPU 数」表示。以下命令均从仓库根目录执行，**每台主机只启动一次**。脚本会自行创建所需的进程。

| 编号 | 规格 | 测试内容 | 运行命令 |
| --- | --- | --- | --- |
| `01` | 1 × 1 | 单卡 FP32、稠密 BF16 和显存复制带宽 | `sh examples/gpu-bench/01-tflops-1x1.sh` |
| `01b` | 1 × 8 | 8 张卡分别运行单卡测试，比较卡间差异 | `sh examples/gpu-bench/01b-tflops-1x8.sh` |
| `02` | 1 × 8 | 机内 56 个方向逐对传输及 8 卡 AllReduce | `sh examples/gpu-bench/02-intra-1x8.sh` |
| `03` | 2 × 1 | 跨机双向传输，分方向计时，另测 2 卡 AllReduce | `sh examples/gpu-bench/03-inter-2x1.sh` |
| `04` | 2 × 8 | 跨机 16 卡 AllReduce | `sh examples/gpu-bench/04-allreduce-2x8.sh` |
| `05` | 1 × 8 | RTX 5090 逐卡短测、60 秒 BF16 持续负载与设备采样 | `python examples/gpu-bench/05-bf16-60s.py` |

- **通信测试**（`02`、`03`、`04`）需要 NCCL，并通过 `/proc/sys/kernel/random/boot_id` 检查进程的主机分布。`02` 还需要 Gloo。
- **双机测试**（`03`、`04`）在两台主机上设置相同的 `MASTER_ADDR` 和 `MASTER_PORT`，指向主节点上双方可达的地址和端口。主节点设 `NODE_RANK=0`，另一台设 `NODE_RANK=1`，然后分别运行同一条命令。
- **持续负载**（`05`）要求 CUDA 和 NVML 都恰好能看到同一组 8 张 RTX 5090，每卡空闲显存超过 2300 MiB。驱动需提供 `libcuda.so.1` 和 `libnvidia-ml.so.1`。60 秒仅指持续负载阶段，另需初始化和短测时间。

## 在训练平台运行

如果平台只提供启动命令输入框，可以在本地导出脚本。导出只用 Python 标准库，无需 GPU。

```sh
python examples/gpu-bench/export.py 02 > /tmp/gpu-intra.sh
```

将生成的脚本全文粘贴到平台，或把文件复制到目标主机后运行 `sh /tmp/gpu-intra.sh`。脚本包含测试源码，目标环境仍需满足上面的硬件和依赖要求。将 `02` 换成表中任一编号即可导出对应测试。

## 解读结果

`01` 至 `04` 输出带 `GPU_BENCH` 前缀的 JSON。单卡测试每个进程各输出一条结果，通信测试的测量结果由全局 rank 0 输出。

| 指标 | 如何比较 |
| --- | --- |
| `fp32_TFLOPS`、`bf16_dense_TFLOPS` | 8192 × 8192 稠密矩阵乘的实测吞吐量，关闭 TF32。PyTorch 报告不支持 BF16 时，短测的 BF16 值为 `null`。 |
| `vram_copy_read_write_GB_s` | 同卡复制 256 MiB，合计读取和写入的字节数。 |
| `one_way_GB_s` | 从 `src_rank` 到 `dst_rank` 的单向带宽。交换源和目标后可检查方向差异。 |
| `algbw_GB_s`、`busbw_GB_s` | AllReduce 算法带宽和按参与进程数折算的总线带宽。比较时保持消息大小、卡数和拓扑一致。 |

`05` 输出带 `BENCH60` 前缀的 JSON。先看各卡的 `summary`，再按 UUID 将 `mapping` 与 `device` 对齐，用 `perf` 和 `sample` 查看掉速时的设备状态。`done` 表示 8 个进程均已正常结束。对外分享日志前请移除主机名、设备 UUID、PCI 地址和网络信息。

## 目录导航

| 目录 | 内容 |
| --- | --- |
| [examples/gpu-bench](examples/gpu-bench/README.md) | 运行样例、单文件导出和训练平台参数 |
| [benchmarks](benchmarks/README.md) | 性能、可用性和稳定性测试，计时方法与指标公式 |
| [diagnostics/gpu](diagnostics/gpu/telemetry.py) | NVML 采样字段和设备状态读取 |
| [common/devices](common/devices/) | CUDA 计时、精度设置和 NVIDIA 设备接口 |
