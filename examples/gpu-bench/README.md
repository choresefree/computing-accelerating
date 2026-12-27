# GPU 与真武 PPU 测试入口

原有的 01 到 05 面向 Linux 上的 NVIDIA GPU，使用带 CUDA 的 PyTorch。机内和跨机通信需要 NCCL，机内脚本还用 Gloo 同步各进程。60 秒复测需要 NVIDIA 驱动提供的 `libcuda.so.1` 和 `libnvidia-ml.so.1`。

这些入口调用[基准测试模块](../../benchmarks/README.md)。有仓库代码时直接运行表中的命令。训练平台只有命令输入框时，先在本地[导出单文件](#导出单文件)。

## 选择测试

规格按「节点数 × 每节点加速卡数」填写。先申请对应资源，再从本目录运行。

| 测试 | 规格 | 命令 |
| --- | --- | --- |
| 单卡 FP32、BF16 和显存复制 | 1 × 1 | `sh 01-tflops-1x1.sh` |
| 8 张卡各自测算力和显存复制 | 1 × 8 | `sh 01b-tflops-1x8.sh` |
| 机内 56 个方向逐对互传、8 卡 AllReduce | 1 × 8 | `sh 02-intra-1x8.sh` |
| 两台主机双向互传、2 卡 AllReduce | 2 × 1 | `sh 03-inter-2x1.sh` |
| 跨两台主机的 16 卡 AllReduce | 2 × 8 | `sh 04-allreduce-2x8.sh` |
| RTX 5090 逐卡短测、60 秒 BF16 持续负载和设备采样 | 1 × 8 | `python 05-bf16-60s.py` |

### GPU 与真武 PPU 通用测试

以下测试都在单机上运行。已用 CPU 张量和模拟命令输出核对逻辑，尚未在 GPU 或 PPU 上实测。

| 测试 | 运行条件 | 命令 |
| --- | --- | --- |
| 清点设备、驱动和显存 | `nvidia-smi` 或 `ppu-smi` | `sh 06-device-check.sh` |
| 主机和设备之间的双向带宽 | 1 张可见卡、PyTorch | `sh 07-host-bandwidth.sh` |
| 前向、反向和 SGD 更新 | 1 张可见卡、PyTorch | `sh 08-train-step.sh` |
| 原生集合通信 | 2 张及以上，需[配置环境变量](#原生集合通信) | `sh 09-collectives.sh` |
| 256 MiB 显存读写校验 | 1 张可见卡、PyTorch | `sh 10-memory-check.sh` |

06 会选择环境里唯一可用的 SMI。两种工具都存在时，用 `ACCELERATOR=gpu` 或 `ACCELERATOR=ppu` 指定工具。可选的 `DEVICE_COUNT` 用来校验 SMI 预期能看到的卡数，例如 `ACCELERATOR=ppu DEVICE_COUNT=8 sh 06-device-check.sh`。SMI 的编号和可见范围可能与训练进程不同。

07、08、10 使用第一张逻辑可见卡。NVIDIA 使用 CUDA 版 PyTorch，真武 810E 使用匹配 SDK 的 [PyTorch for SAIL](https://github.com/t-head/pytorch-for-sail)，两者都通过 `torch.cuda` 访问设备。07 默认测试可分页内存。要比较锁页内存，在支持锁页的环境单独执行 `HOST_MEMORY=pinned sh 07-host-bandwidth.sh`。

### 原生集合通信

09 直接调用已编译的单机非 MPI 测试程序。按硬件使用 [nccl-tests](https://github.com/NVIDIA/nccl-tests) 或 [pccl-tests](https://github.com/t-head/pccl-tests)，确保编译环境与运行时匹配。`TESTS_BIN` 填写目标主机上包含 `*_perf` 的目录绝对路径，`DEVICE_COUNT` 填写本次要用的已分配卡数。

```sh
# NVIDIA GPU
COMM_BACKEND=nccl DEVICE_COUNT=2 TESTS_BIN=/opt/nccl-tests/build \
  COLLECTIVE=all_reduce sh 09-collectives.sh

# 真武 PPU
COMM_BACKEND=pccl DEVICE_COUNT=2 TESTS_BIN=/opt/pccl-tests/build \
  COLLECTIVE=all_gather sh 09-collectives.sh
```

两种后端都可选择 `all_reduce`（默认）、`all_gather` 或 `reduce_scatter`。只支持默认的 13 列双模式报告。工具未打印版本标识时，需自行核对二进制与 `COMM_BACKEND` 是否一致。工具超时、正确性校验失败或报告不完整时，脚本会以非零状态退出。

## 导出单文件

在本目录运行下列命令，将生成的 Shell 命令全文粘贴到训练平台。也可以将生成文件单独拷贝到目标机器后用 `sh` 执行。

```sh
python export.py 02 > /tmp/gpu-intra.sh
```

可将 `02` 换成任一样例编号，执行 `python export.py --help` 查看列表。导出仅使用 Python 标准库，目标机器仍需具备对应的运行环境。导出的命令在临时目录中释放所需模块，执行完自动清理。修改实现后请重新导出。

导出只包含测试源码。06 和 09 所需的工具由运行镜像提供，环境变量也在运行时设置。例如在已分配两张 PPU 的主机上运行导出的 ReduceScatter 测试。

```sh
python export.py 09 > /tmp/collective.sh
COMM_BACKEND=pccl DEVICE_COUNT=2 TESTS_BIN=/opt/pccl-tests/build \
  COLLECTIVE=reduce_scatter sh /tmp/collective.sh
```

## 在训练平台运行

- 每台主机只启动一份脚本，01 到 04 已调用 PyTorch 分布式启动器。双机使用同一份导出内容。
- 双机任务在两台主机执行同一份脚本。两边使用相同且可达的 `MASTER_ADDR` 和 `MASTER_PORT`，分别设置 `NODE_RANK=0`、`NODE_RANK=1`。未提供 `NODE_RANK` 时回退到 `RANK`，此时它必须表示节点序号。两台主机要能读取各自的 Linux boot ID，容器屏蔽或虚拟化这个标识时需单独核对部署位置。
- 针对单机和双机各跑一轮，可在单机依次执行 01b 和 02，再在两台主机上依次执行 03 和 04。双机先等两边的 03 都退出再启动 04。03 每台只使用第一张可见卡。
- 复测脚本 05 自行启动 8 个进程，每台主机只执行一次。确认已获分配 8 张 RTX 5090，并检查 CUDA 和 NVML 都恰好可见这 8 张卡。可选填 `TARGET_NODE` 和平台提供的 `ACTUAL_NODE` 校验节点，或设置 `TARGET_ID_MAP`（以序号为键、GPU UUID 为值的 JSON 对象）校验设备集合。这些检查只验证调度结果。

输出字段和计算方式见[结果说明](../../benchmarks/README.md#读取结果)。
