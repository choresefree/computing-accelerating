# computing-accelerating

[简体中文](README.md) · **English**

Benchmark and diagnose NVIDIA GPUs and Zhenwu PPUs. Run the benchmarks from a Linux checkout or export a single shell script for a training platform.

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

## Repository guide

| Path | Contents |
| --- | --- |
| [examples/gpu-bench](examples/gpu-bench/README.md) | Launch scripts, single-file export, and training platform settings (Chinese guide) |
| [benchmarks](benchmarks/README.md) | Performance, availability, and stability tests, timing methods, and formulas (Chinese guide) |
| [diagnostics/gpu](diagnostics/gpu/telemetry.py) | NVML telemetry fields and device readings |
| [common/devices](common/devices/) | CUDA timing, precision settings, and NVIDIA device interfaces |
