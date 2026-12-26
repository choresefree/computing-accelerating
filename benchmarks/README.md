# GPU 基准测试

从[运行样例](../examples/gpu-bench/README.md)选择卡数和节点数。下表中的文件是各项测试的实现入口，同一测试在不同拓扑下共用代码。

| 测试 | 实现 | 样例 |
| --- | --- | --- |
| 逐卡短测 | [单卡执行器](runners/single_gpu.py)、[稠密矩阵乘](performance/compute/matmul.py)、[显存复制](performance/memory/bandwidth.py) | 01、01b |
| 机内与机间通信 | [通信执行器](performance/communication/__main__.py)、[单向互传](performance/communication/point_to_point.py)、[AllReduce](performance/communication/all_reduce.py) | 02、03、04 |
| 可用性检查 | [设备数量与身份](availability/device.py)、[物理主机分布](availability/topology.py) | 随相应测试执行 |
| 60 秒稳定性 | [BF16 持续负载](stability/stress/bf16.py)、[GPU 状态采样](../diagnostics/gpu/telemetry.py) | 05 |

[CUDA 计时与精度设置](../common/devices/cuda.py)和 [NVIDIA 设备接口](../common/devices/nvidia.py)由测试与诊断模块复用。[统一日志输出](reporting.py)保留了原有格式。

## 读取结果

01 到 04 在标准输出打印带 `GPU_BENCH` 前缀的 JSON。逐卡测试看每个进程的结果，通信结果看全局 rank 0。

- **算力**　`fp32_TFLOPS` 和 `bf16_dense_TFLOPS` 基于 8192 × 8192 稠密矩阵乘，每次计 2 × 8192³ 次浮点运算。关闭 TF32，预热 10 次，再用 CUDA 事件计时 50 次。PyTorch 报告不支持 BF16 时该项为 `null`。
- **显存带宽**　`vram_copy_read_write_GB_s` 统计同卡 256 MiB 复制的读写总字节数。01 和 01b 改编自 `scripts/gpu_specifications.py`。
- **机内与跨机带宽**　`one_way_GB_s` 为 64 MiB GPU 张量从 `src_rank` 发往 `dst_rank` 的单向有效带宽。两个方向分开测量，各预热 3 次，取 3 轮、每轮 12 次的中位数。
- **AllReduce**　用 FP32 测 16、64、256、1024 MiB，预热 5 次，取 3 轮、每轮 10 次的中位数。每轮采用最慢进程的耗时。`algbw_GB_s` 是单个 rank 的消息大小除以耗时，`busbw_GB_s` 是算法带宽乘以 2 ×（进程数 − 1）/ 进程数。比较时需对齐消息大小、卡数和拓扑。

05 的日志前缀是 `BENCH60`。先用 `mapping` 和 `device` 的 UUID 对齐 CUDA 序号和 NVML 设备。每 200 毫秒左右记录一次 `sample`，按 `config.fields` 解读频率、温度、功率、限制标志、显存和进程数。每秒左右的 `perf` 记录短期波动，`summary` 给出每卡全程的 CUDA 事件吞吐量和墙钟吞吐量，`done` 表示 8 个进程均成功结束。

容器中的进程计数可能看不到其他任务。判断是否争用时，结合宿主机的进程级 SM 指标，按设备 UUID 和时间对齐。分享日志前去掉节点名、设备 UUID、PCI 地址及网络信息。
