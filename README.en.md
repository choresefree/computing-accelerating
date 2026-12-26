# computing-accelerating

[简体中文](README.md) · **English**

Measure GPU compute throughput, local memory bandwidth, and communication within and across hosts. Run the benchmarks from a Linux checkout or export a single shell script for a training platform.

On a new eight-GPU host, start with `01b` to compare compute and memory bandwidth across cards. Run `02` to check the links between them. If one RTX 5090 is slower than its peers, use `05` to compare throughput with clock speed, temperature, and power over the same interval.

## Quick start

Use a Linux host with at least one visible NVIDIA GPU. The `python` command must point to a Python 3 environment with CUDA-enabled PyTorch. This example uses the first visible GPU.

```sh
git clone --branch pre-master https://github.com/choresefree/computing-accelerating.git
cd computing-accelerating
sh examples/gpu-bench/01-tflops-1x1.sh
```

Find the line in standard output that starts with `GPU_BENCH` and contains a JSON record with `test` set to `single_gpu`. Check `model` and `gpu` first, then read `fp32_TFLOPS`, `bf16_dense_TFLOPS`, and `vram_copy_read_write_GB_s`.

## Choose a benchmark

The shape is **hosts × GPUs per host**. Run each command from the repository root **once per host**. The scripts launch their own worker processes.

| ID | Shape | Measurement | Command |
| --- | --- | --- | --- |
| `01` | 1 × 1 | FP32, dense BF16, and device-local memory copy bandwidth | `sh examples/gpu-bench/01-tflops-1x1.sh` |
| `01b` | 1 × 8 | Independent single-GPU measurements on all eight cards | `sh examples/gpu-bench/01b-tflops-1x8.sh` |
| `02` | 1 × 8 | All 56 directed GPU pairs within a host and eight-GPU AllReduce | `sh examples/gpu-bench/02-intra-1x8.sh` |
| `03` | 2 × 1 | Cross-host transfers timed separately in each direction and two-GPU AllReduce | `sh examples/gpu-bench/03-inter-2x1.sh` |
| `04` | 2 × 8 | Sixteen-GPU AllReduce across two hosts | `sh examples/gpu-bench/04-allreduce-2x8.sh` |
| `05` | 1 × 8 | RTX 5090 short tests, 60 seconds of sustained BF16 load, and device telemetry | `python examples/gpu-bench/05-bf16-60s.py` |

- **Communication tests** (`02`, `03`, `04`) require NCCL and read `/proc/sys/kernel/random/boot_id` to verify process placement. Test `02` also requires Gloo.
- **Two-host tests** (`03`, `04`) require the same `MASTER_ADDR` and `MASTER_PORT` on both hosts. Use an address and port on the first host that both hosts can reach. Set `NODE_RANK=0` on the first host and `NODE_RANK=1` on the second, then run the same command on each.
- **Sustained load** (`05`) requires CUDA and NVML to see exactly the same eight RTX 5090 cards. Each card needs more than 2300 MiB of free memory. The driver must provide `libcuda.so.1` and `libnvidia-ml.so.1`. Allow extra time for initialization and short tests before the 60-second load.

## Run on a training platform

If the platform only accepts a launch command, export a script locally. Export uses only the Python standard library and works without a GPU.

```sh
python examples/gpu-bench/export.py 02 > /tmp/gpu-intra.sh
```

Paste the entire script into the launch field, or copy it to the target host and run `sh /tmp/gpu-intra.sh`. The script bundles the benchmark source. The target still needs the hardware and dependencies listed above. Replace `02` with any ID from the table to export that benchmark.

## Read the results

Tests `01` through `04` emit JSON prefixed with `GPU_BENCH`. Each worker reports its own single-GPU result. Global rank 0 reports communication measurements.

| Metric | Interpretation |
| --- | --- |
| `fp32_TFLOPS`, `bf16_dense_TFLOPS` | Measured throughput for dense 8192 × 8192 matrix multiplication with TF32 disabled. The short test reports `null` for BF16 if PyTorch reports no BF16 support. |
| `vram_copy_read_write_GB_s` | Counts bytes read and written during a 256 MiB copy on the same GPU. |
| `one_way_GB_s` | Bandwidth from `src_rank` to `dst_rank`. Compare the reverse pair to spot directional differences. |
| `algbw_GB_s`, `busbw_GB_s` | AllReduce algorithm bandwidth and bus bandwidth scaled by the number of participating ranks. Match message size, GPU count, and topology when comparing results. |

Test `05` emits JSON prefixed with `BENCH60`. Start with each GPU's `summary`. Match `mapping` to `device` by UUID, then compare `perf` and `sample` at the time of a slowdown. A `done` record means all eight workers finished successfully. Remove hostnames, device UUIDs, PCI addresses, and network details before sharing logs.

## Repository guide

| Path | Contents |
| --- | --- |
| [examples/gpu-bench](examples/gpu-bench/README.md) | Launch scripts, single-file export, and training platform settings (Chinese guide) |
| [benchmarks](benchmarks/README.md) | Performance, availability, and stability tests, timing methods, and formulas (Chinese guide) |
| [diagnostics/gpu](diagnostics/gpu/telemetry.py) | NVML telemetry fields and device readings |
| [common/devices](common/devices/) | CUDA timing, precision settings, and NVIDIA device interfaces |
