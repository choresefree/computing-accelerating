# GPU 与真武 PPU 基准测试

从[运行样例](../examples/gpu-bench/README.md)选择卡数和节点数。下表中的文件是各项测试的实现入口，同一测试在不同拓扑下共用代码。

| 测试 | 实现 | 样例 |
| --- | --- | --- |
| 逐卡短测 | [单卡执行器](runners/single_gpu.py)、[稠密矩阵乘](performance/compute/matmul.py)、[显存复制](performance/memory/bandwidth.py) | 01、01b |
| 机内与机间通信 | [通信执行器](performance/communication/__main__.py)、[单向互传](performance/communication/point_to_point.py)、[AllReduce](performance/communication/all_reduce.py) | 02、03、04 |
| 可用性检查 | [设备数量与身份](availability/device.py)、[物理主机分布](availability/topology.py) | 随相应测试执行 |
| 60 秒稳定性 | [BF16 持续负载](stability/stress/bf16.py)、[GPU 状态采样](../diagnostics/gpu/telemetry.py) | 05 |
| 设备清点 | [SMI 查询与数量校验](availability/smi.py) | 06 |
| 主机与设备间带宽 | [双向拷贝与回读校验](performance/memory/host.py) | 07 |
| 训练吞吐 | [合成训练步](performance/compute/train_step.py) | 08 |
| 原生集合通信 | [NCCL / PCCL 测试工具适配](performance/communication/vendor.py) | 09 |
| 显存读写 | [五种模式抽检](availability/memory.py) | 10 |

[CUDA 计时与精度设置](../common/devices/cuda.py)和 [NVIDIA 设备接口](../common/devices/nvidia.py)由测试与诊断模块复用。[统一日志输出](reporting.py)保留了原有格式。

## 读取结果

除 05 外，结果均为标准输出中带 `GPU_BENCH` 前缀的单行 JSON。01 和 01b 看每个进程的结果，02 至 04 看全局 rank 0。

- **算力**　`fp32_TFLOPS` 和 `bf16_dense_TFLOPS` 基于 8192 × 8192 稠密矩阵乘，每次计 2 × 8192³ 次浮点运算。关闭 TF32，预热 10 次，再用 CUDA 事件计时 50 次。PyTorch 报告不支持 BF16 时该项为 `null`。
- **显存带宽**　`vram_copy_read_write_GB_s` 统计同卡 256 MiB 复制的读写总字节数。01 和 01b 改编自 `scripts/gpu_specifications.py`。
- **机内与跨机带宽**　`one_way_GB_s` 为 64 MiB GPU 张量从 `src_rank` 发往 `dst_rank` 的单向有效带宽。两个方向分开测量，各预热 3 次，取 3 轮、每轮 12 次的中位数。
- **AllReduce**　用 FP32 测 16、64、256、1024 MiB，预热 5 次，取 3 轮、每轮 10 次的中位数。每轮采用最慢进程的耗时。`algbw_GB_s` 是单个 rank 的消息大小除以耗时，`busbw_GB_s` 是算法带宽乘以 2 ×（进程数 − 1）/ 进程数。比较时需对齐消息大小、卡数和拓扑。

05 的日志前缀是 `BENCH60`。先用 `mapping` 和 `device` 的 UUID 对齐 CUDA 序号和 NVML 设备。每 200 毫秒左右记录一次 `sample`，按 `config.fields` 解读频率、温度、功率、限制标志、显存和进程数。每秒左右的 `perf` 记录短期波动，`summary` 给出每卡全程的 CUDA 事件吞吐量和墙钟吞吐量，`done` 表示 8 个进程均成功结束。

容器中的进程计数可能看不到其他任务。判断是否争用时，结合宿主机的进程级 SM 指标，按设备 UUID 和时间对齐。分享日志前去掉节点名、设备 UUID、PCI 地址及网络信息。

### GPU 与真武 PPU 单机测试

06 到 10 已验证模拟工具输出和 CPU 张量上的计算逻辑，待两类硬件实测。07、08、10 用 `gpu` 表示 PyTorch 的逻辑设备序号，在真武上也是如此。

| 编号与 `test` 字段 | 结果与口径 |
| --- | --- |
| 06 · `device_check` | `count` 为 [NVIDIA SMI](https://docs.nvidia.com/deploy/nvidia-smi/index.html) 或 [PPU-SMI](https://help.aliyun.com/zh/document_detail/2996754.html) 枚举的设备数。设备数为零、编号重复或与指定数量不符都会失败。无可用显存读数时记为 `null`。 |
| 07 · `host_bandwidth` | 64 MiB 单向传输，每个方向预热 3 次，取 3 轮、每轮 10 次的带宽中位数。按单向字节数计算 `h2d_GB_s` 和 `d2h_GB_s`，每轮末同步，最后比对全部回读数据。 |
| 08 · `train_step` | 固定 256 个样本，FP32 两层全连接网络，含前向、交叉熵、反向和 SGD 更新。预热 5 步，逐步同步计时 30 步。报告吞吐、P50/P95、末步损失、已分配和预留显存峰值。检查损失及首层权重为有限值，且首层权重已更新。 |
| 09 · `vendor_collective` | 调用 [nccl-tests](https://github.com/NVIDIA/nccl-tests) 或 [pccl-tests](https://github.com/t-head/pccl-tests) 测 16、32、64、128 MiB 的 FP32 消息。以 `size_bytes` 为实际字节数。分别比较同一算子和 `mode` 下的耗时、算法带宽和总线带宽。全部 8 条结果校验通过才输出。 |
| 10 · `memory_check` | 在同一块 256 MiB 显存依次写全零、全一、两种交替位和递增序号，在主机端按 32 位字比对。`mismatched_words` 各项都应为零。抽检范围仅限本次分配，无法覆盖全卡或替代 ECC 诊断。 |

07、08、10 用 PyTorch 独立实现，不依赖外部测试套件。需要进一步定位问题时，可以参考 [nvbandwidth](https://github.com/NVIDIA/nvbandwidth) 的互连测试、[TorchBench](https://github.com/pytorch/benchmark) 的模型负载和 [cuda_memtest](https://github.com/ComputationalRadiationPhysics/cuda_memtest) 的显存测试。不同负载和计时方法的结果应分开比较。
