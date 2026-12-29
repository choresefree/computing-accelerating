# computing-accelerating

[简体中文](README.md) · **English**

Benchmark and diagnose NVIDIA GPUs and Zhenwu PPUs. Run the benchmarks from a Linux checkout or export a single shell script for a training platform. The independent [PyTorch training metering](#pytorch-training-metering) module estimates parameter and multimodal token counts during training.

On a new host with eight NVIDIA GPUs, start with `01b` to compare compute and memory bandwidth across cards. Run `02` to check the links between them. If one RTX 5090 is slower than its peers, use `05` to compare throughput with clock speed, temperature, and power over the same interval.

## Quick start

**NVIDIA GPU** · Use a Linux host with at least one visible GPU. The `python` command must point to a Python 3 environment with CUDA-enabled PyTorch. This example uses the first visible GPU.

```sh
git clone --branch pre-master https://github.com/choresefree/computing-accelerating.git
cd computing-accelerating
sh examples/gpu-bench/01-tflops-1x1.sh
```

Find the line in standard output that starts with `GPU_BENCH` and contains a JSON record with `test` set to `single_gpu`. Check `model` and `gpu` first, then read `fp32_TFLOPS`, `bf16_dense_TFLOPS`, and `vram_copy_read_write_GB_s`.

**Zhenwu PPU** · On an 810E host with `ppu-smi` and [PyTorch for SAIL](https://github.com/t-head/pytorch-for-sail), run these commands from the repository root to list devices and test one training workload.

```sh
ACCELERATOR=ppu sh examples/gpu-bench/06-device-check.sh
sh examples/gpu-bench/08-train-step.sh
```

Examples `06` through `10` target both GPUs and PPUs. Their parsing and computation have been checked with simulated tool output and CPU tensors. Hardware validation on both platforms is pending. Examples `01` through `05` target NVIDIA hardware.

## Choose a benchmark

The shape is **hosts × devices per host**. Run each command from the repository root **once per host**. The scripts launch their own worker processes.

| ID | Shape | Measurement | Command |
| --- | --- | --- | --- |
| `01` | 1 × 1 | FP32, dense BF16, and device-local memory copy bandwidth | `sh examples/gpu-bench/01-tflops-1x1.sh` |
| `01b` | 1 × 8 | Independent single-GPU measurements on all eight cards | `sh examples/gpu-bench/01b-tflops-1x8.sh` |
| `02` | 1 × 8 | All 56 directed GPU pairs within a host and eight-GPU AllReduce | `sh examples/gpu-bench/02-intra-1x8.sh` |
| `03` | 2 × 1 | Cross-host transfers timed separately in each direction and two-GPU AllReduce | `sh examples/gpu-bench/03-inter-2x1.sh` |
| `04` | 2 × 8 | Sixteen-GPU AllReduce across two hosts | `sh examples/gpu-bench/04-allreduce-2x8.sh` |
| `05` | 1 × 8 | RTX 5090 short tests, 60 seconds of sustained BF16 load, and device telemetry | `python examples/gpu-bench/05-bf16-60s.py` |
| `06` | 1 × N | Device count, model, driver, and memory as reported by SMI | `sh examples/gpu-bench/06-device-check.sh` |
| `07` | 1 × 1 | Host-to-device and device-to-host bandwidth with a round-trip check | `sh examples/gpu-bench/07-host-bandwidth.sh` |
| `08` | 1 × 1 | Synthetic training throughput, P50/P95 step time, and peak memory | `sh examples/gpu-bench/08-train-step.sh` |
| `09` | 1 × N, N ≥ 2 | Native NCCL or PCCL collectives, with the tool and device count set below | `sh examples/gpu-bench/09-collectives.sh` |
| `10` | 1 × 1 | Five patterns in a 256 MiB allocation owned by the test process | `sh examples/gpu-bench/10-memory-check.sh` |

- **Communication tests** (`02`, `03`, `04`) require NCCL and read `/proc/sys/kernel/random/boot_id` to verify process placement. Test `02` also requires Gloo.
- **Two-host tests** (`03`, `04`) require the same `MASTER_ADDR` and `MASTER_PORT` on both hosts. Use an address and port on the first host that both hosts can reach. Set `NODE_RANK=0` on the first host and `NODE_RANK=1` on the second, then run the same command on each.
- **Sustained load** (`05`) requires CUDA and NVML to see exactly the same eight RTX 5090 cards. Each card needs more than 2300 MiB of free memory. The driver must provide `libcuda.so.1` and `libnvidia-ml.so.1`. Allow extra time for initialization and short tests before the 60-second load.
- **Inventory** (`06`) requires only Python 3 and either `nvidia-smi` or `ppu-smi`. Optionally set `DEVICE_COUNT` to check the expected count. SMI may list more devices than the training process can access.
- **Single-device tests** (`07`, `08`, `10`) use the first device visible to PyTorch. PyTorch for SAIL also uses the `torch.cuda` API. Test `07` uses pageable host memory by default. Set `HOST_MEMORY=pinned` to measure pinned memory.
- **Native collectives** (`09`) require a local build of [nccl-tests](https://github.com/NVIDIA/nccl-tests) or [pccl-tests](https://github.com/t-head/pccl-tests). For two allocated PPUs, export `COMM_BACKEND=pccl`, `DEVICE_COUNT=2`, and `TESTS_BIN=/opt/pccl-tests/build`. Set `COLLECTIVE` to `all_reduce` (default), `all_gather`, or `reduce_scatter`.

## Run on a training platform

If the platform only accepts a launch command, export a script locally. Export uses only the Python standard library and works without a GPU.

```sh
python examples/gpu-bench/export.py 02 > /tmp/gpu-intra.sh
```

Paste the entire script into the launch field, or copy it to the target host and run `sh /tmp/gpu-intra.sh`. The script bundles the benchmark source. The target still needs the hardware and dependencies listed above. Replace `02` with any ID from the table to export that benchmark.

## Read the results

All tests except `05` emit JSON prefixed with `GPU_BENCH`. Each worker reports its own result in `01` and `01b`. Global rank 0 reports communication measurements in `02` through `04`.

| Metric | Interpretation |
| --- | --- |
| `fp32_TFLOPS`, `bf16_dense_TFLOPS` | Measured throughput for dense 8192 × 8192 matrix multiplication with TF32 disabled. The short test reports `null` for BF16 if PyTorch reports no BF16 support. |
| `vram_copy_read_write_GB_s` | Counts bytes read and written during a 256 MiB copy on the same GPU. |
| `one_way_GB_s` | Bandwidth from `src_rank` to `dst_rank`. Compare the reverse pair to spot directional differences. |
| `algbw_GB_s`, `busbw_GB_s` | AllReduce algorithm bandwidth and bus bandwidth scaled by the number of participating ranks. Match message size, GPU count, and topology when comparing results. |
| `h2d_GB_s`, `d2h_GB_s` | Effective bandwidth in each direction between host and device. Compare runs with the same `host_memory` mode. |
| `samples_per_second`, `step_p95_ms` | Training throughput and tail latency for a two-layer network with fixed inputs. Excludes data loading. |
| `mode`, `wrong` | Native collectives report in-place and out-of-place measurements separately. Incorrect or missing results fail the test. |
| `mismatched_words` | Number of incorrect 32-bit words for each pattern. A clean result covers only the tested allocation. |

Test `05` emits JSON prefixed with `BENCH60`. Start with each GPU's `summary`. Match `mapping` to `device` by UUID, then compare `perf` and `sample` at the time of a slowdown. A `done` record means all eight workers finished successfully. Remove hostnames, device UUIDs, PCI addresses, and network details before sharing logs.

## PyTorch training metering

The [metering module](metering/) is adapted from `graph/sitecustomize.py` in `computing-metering` at `3d2a904`. It is off by default. Wrap the original command with [run.sh](examples/training-metering/run.sh) to enable it without editing the training script. Run these examples from the repository root with PyTorch installed.

```sh
# Single CPU process. Expect 9 parameters and 245 tokens.
sh examples/training-metering/run.sh

# Two CPU processes. Expect 9 parameters and 490 tokens across both ranks.
sh examples/training-metering/run.sh python -m torch.distributed.run \
  --nnodes=1 --master-addr=127.0.0.1 --nproc-per-node=2 examples/training-metering/toy.py packed

# Replace python train.py with your training command.
sh examples/training-metering/run.sh python train.py
```

**To distribute a single ZIP**, export to a new file from the repository root. Copy it to a path accessible to every training process and set the environment on launch. This example assumes the file is at `/tmp/accelerating-metering.zip` on each host.

```sh
python examples/training-metering/export.py /tmp/accelerating-metering.zip

TRAIN_OBS_ENABLED=1 TRAIN_OBS_BACKEND=metering \
  PYTHONPATH="/tmp/accelerating-metering.zip${PYTHONPATH:+:$PYTHONPATH}" python train.py
```

The launcher relies on Python importing `sitecustomize` at startup. If the environment already has one, keep that entry point, add the repository root to `PYTHONPATH`, then run `import metering` and call `metering.install()` in the existing hook. Running `python -S` skips automatic loading.

**Reading the logs**

- Rank 0 writes JSON to stdout with the default prefix `[ACCELERATING-METERING]:`. Set `TRAIN_OBS_LOG_PREFIX` to match an existing collector. The first completed backward pass triggers a report attempt. Later backward passes trigger reports about every 60 seconds. Normal exit emits `final=true`.
- `total_params` and `trainable_params` describe the first trainable model detected. Shared parameters and data-parallel replicas count once. Freezing or unfreezing parameters later does not update these fields.
- Each forward pass contributes to `total` only after its backward pass completes. The `breakdown` fields are `text`, `vision`, `action` and `other`. Each record is cumulative for the current run. **Never add snapshots together.**
- Use only a record with both `metering_status=estimated` and `final=true` as the final estimate. Treat `unsupported`, `incomplete` or a missing final record as unknown. Do not use these estimates for billing.

**Scope** · The probe temporarily traces PyTorch operations during the first forward pass. It recognizes specific multimodal layouts in single-threaded eager execution. Text-only, compiled and multi-model training are outside its scope. Verified on PyTorch 2.8 with a single CPU process and full-world DDP over Gloo. One-dimensional FSDP2, GPU and PPU training remain unverified.

## Benchmark code sources

Select an ID to open the launch script or an implementation link to inspect the benchmark. Internal scripts are identified by filename only. Projects marked “Reference only” contribute no source code and are never invoked.

| ID | Implementation | Code origin | External tools and references |
| --- | --- | --- | --- |
| [`01`](examples/gpu-bench/01-tflops-1x1.sh) | [Matrix multiplication](benchmarks/performance/compute/matmul.py), [memory copy](benchmarks/performance/memory/bandwidth.py) | Adapted from the training platform's `gpu_specifications.py` | Uses [PyTorch](https://github.com/pytorch/pytorch) matrix multiplication and tensor copy operations |
| [`01b`](examples/gpu-bench/01b-tflops-1x8.sh) | [Per-device runner](benchmarks/runners/single_gpu.py) | Runs the tests adapted from `gpu_specifications.py` in `01` independently on each card | Uses [torch.distributed.run](https://github.com/pytorch/pytorch/blob/main/torch/distributed/run.py) to launch eight processes |
| [`02`](examples/gpu-bench/02-intra-1x8.sh) | [Point-to-point](benchmarks/performance/communication/point_to_point.py), [AllReduce](benchmarks/performance/communication/all_reduce.py) | Extracted from the single-host script `02-intra-1x8.sh` | Uses [torch.distributed](https://github.com/pytorch/pytorch/blob/main/torch/distributed/distributed_c10d.py) with Gloo for coordination and NCCL for transfers |
| [`03`](examples/gpu-bench/03-inter-2x1.sh) | [Point-to-point](benchmarks/performance/communication/point_to_point.py), [AllReduce](benchmarks/performance/communication/all_reduce.py) | Extracted from the cross-host script `03-inter-2x1.sh`. Shares timing logic with `02` | Uses the NCCL backend of [torch.distributed](https://github.com/pytorch/pytorch/blob/main/torch/distributed/distributed_c10d.py) |
| [`04`](examples/gpu-bench/04-allreduce-2x8.sh) | [AllReduce](benchmarks/performance/communication/all_reduce.py) | Extracted from the two-host, 16-GPU script `04-allreduce-2x8.sh` | Uses the NCCL backend of [torch.distributed](https://github.com/pytorch/pytorch/blob/main/torch/distributed/distributed_c10d.py) |
| [`05`](examples/gpu-bench/05-bf16-60s.py) | [Sustained load](benchmarks/stability/stress/bf16.py), [telemetry](diagnostics/gpu/telemetry.py) | Extracted from the RTX 5090 retest script `probe.py`. Reuses matrix multiplication from `01` | Calls [NVIDIA NVML](https://docs.nvidia.com/deploy/nvml-api/latest/index.html) to sample device state |
| [`06`](examples/gpu-bench/06-device-check.sh) | [Device inventory](benchmarks/availability/smi.py) | This repository implements CSV parsing and device count checks | Runs [nvidia-smi](https://docs.nvidia.com/deploy/nvidia-smi/index.html) or [ppu-smi](https://help.aliyun.com/zh/document_detail/2996754.html) |
| [`07`](examples/gpu-bench/07-host-bandwidth.sh) | [Host transfers](benchmarks/performance/memory/host.py) | Independent PyTorch implementation of transfer timing and round-trip checks | Reference only · [NVIDIA/nvbandwidth](https://github.com/NVIDIA/nvbandwidth) |
| [`08`](examples/gpu-bench/08-train-step.sh) | [Synthetic training step](benchmarks/performance/compute/train_step.py) | Independent PyTorch training loop for a two-layer network | Reference only · [TorchBench](https://github.com/pytorch/benchmark) |
| [`09`](examples/gpu-bench/09-collectives.sh) | [Collective adapter](benchmarks/performance/communication/vendor.py) | This repository launches the programs and validates their reports. The upstream tools run the benchmarks | Runs `*_perf` binaries built from [NVIDIA/nccl-tests](https://github.com/NVIDIA/nccl-tests) or [t-head/pccl-tests](https://github.com/t-head/pccl-tests) |
| [`10`](examples/gpu-bench/10-memory-check.sh) | [Memory readback](benchmarks/availability/memory.py) | Independent PyTorch implementation of five write and verification patterns | Reference only · [cuda_memtest](https://github.com/ComputationalRadiationPhysics/cuda_memtest) |

Tests `02` through `04` share a [communication runner](benchmarks/performance/communication/__main__.py) and follow [NVIDIA's AllReduce bus bandwidth formula](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md#allreduce). They run without installing `nccl-tests`.

See the original commits for [`01` through `05`, including `01b`](https://github.com/choresefree/computing-accelerating/commit/b90991ccc8e25ecf7ec598631474ca5f63e40b82) and [`06` through `10`](https://github.com/choresefree/computing-accelerating/commit/3cd91948554c0baa3ea3e28924ec6035a3b6c759).

## Repository guide

| Path | Contents |
| --- | --- |
| [examples/gpu-bench](examples/gpu-bench/README.md) | Launch scripts, single-file export, and training platform settings (Chinese guide) |
| [examples/training-metering](examples/training-metering/) | Training launcher, CPU example and ZIP export |
| [metering](metering/) | PyTorch probe, input layout detection, token counting and distributed aggregation |
| [benchmarks](benchmarks/README.md) | Performance, availability, and stability tests, timing methods, and formulas (Chinese guide) |
| [diagnostics/gpu](diagnostics/gpu/telemetry.py) | NVML telemetry fields and device readings |
| [common/devices](common/devices/) | CUDA timing, precision settings, and NVIDIA device interfaces |
