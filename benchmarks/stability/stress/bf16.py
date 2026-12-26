"""Run a 60-second dense BF16 benchmark and sample all eight RTX 5090 GPUs via NVML."""

import argparse
import multiprocessing as mp
import os
import time

from benchmarks.availability.device import check_gpu_ids, check_node, select_device
from benchmarks.performance.compute import MATRIX_N
from benchmarks.reporting import emit
from common.devices.nvidia import devices, nvml, uid_by_cuda
from diagnostics.gpu.telemetry import FIELDS, describe, measure

GPU_COUNT = 8
DURATION = 60.0
BATCH = 16


def worker(rank, barrier, uuids):
    import torch

    from benchmarks.performance.compute.matmul import buffers, measure_matmul, tflops
    from common.devices.cuda import configure_matmul

    select_device(rank, GPU_COUNT, exact=True)
    uid, bus = uid_by_cuda(rank)
    props = torch.cuda.get_device_properties(rank)
    if "5090" not in props.name or uid not in uuids:
        raise RuntimeError("Expected 8 RTX 5090 GPUs with matching CUDA and NVML UUIDs")
    free, _ = torch.cuda.mem_get_info()
    emit(
        "mapping",
        rank=rank,
        uuid=uid,
        bus=bus,
        model=props.name,
        torch=torch.__version__,
        cuda=torch.version.cuda,
        free_MiB=round(free / 2**20, 1),
    )
    if free <= 2300 * 2**20:
        raise RuntimeError(f"GPU {rank} needs more than 2300 MiB of free memory")
    configure_matmul()
    torch.cuda.manual_seed(42 + rank)
    with torch.inference_mode():
        barrier.wait()
        emit("short", rank=rank, dtype="fp32", **measure_matmul(buffers(torch.float32)))
        torch.cuda.empty_cache()
        arrays = buffers(torch.bfloat16)
        emit("short", rank=rank, dtype="bf16", **measure_matmul(arrays))
        barrier.wait()
        a, b, out = arrays
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter()
        emit("begin", rank=rank)
        last = t0
        total_ms = 0.0
        steps = 0
        partial = 0.0
        batches = 0
        while True:
            start.record()
            for _ in range(BATCH):
                torch.mm(a, b, out=out)
            end.record()
            end.synchronize()
            ms = start.elapsed_time(end)
            total_ms += ms
            partial += ms
            steps += BATCH
            batches += BATCH
            now = time.perf_counter()
            if now - last >= 1 or now - t0 >= DURATION:
                emit(
                    "perf",
                    rank=rank,
                    sec=round(now - t0, 5),
                    window=now - last,
                    steps=batches,
                    cuda_ms=partial,
                    tflops=tflops(batches, partial / 1000),
                    wall_tflops=tflops(batches, now - last),
                )
                partial = 0.0
                batches = 0
                last = now
            if now - t0 >= DURATION:
                break
        if not torch.isfinite(out).all().item():
            raise RuntimeError(f"Non-finite result on GPU {rank}")
        emit(
            "summary",
            rank=rank,
            seconds=now - t0,
            steps=steps,
            cuda_ms=total_ms,
            tflops=tflops(steps, total_ms / 1000),
            wall_tflops=tflops(steps, now - t0),
        )
        barrier.wait()


def run(lib):
    # Keep the parent free of CUDA contexts. Each spawned worker owns one GPU.
    devs = dict(devices(lib))
    check_gpu_ids(devs, GPU_COUNT)
    for idx, (uuid, handle) in enumerate(devs.items()):
        emit("device", idx=idx, uuid=uuid, **describe(lib, handle))
    emit("config", node=os.getenv("ACTUAL_NODE"), n=MATRIX_N, duration=DURATION, fields=FIELDS)
    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(GPU_COUNT, timeout=90)
    procs = [ctx.Process(target=worker, args=(r, barrier, tuple(devs))) for r in range(GPU_COUNT)]
    deadline = time.monotonic() + 250
    nxt = time.monotonic()
    try:
        for p in procs:
            p.start()
        while any(p.is_alive() for p in procs):
            if any(p.exitcode not in (None, 0) for p in procs):
                raise RuntimeError("worker failed")
            if time.monotonic() > deadline:
                raise TimeoutError()
            emit("sample", readings=[measure(lib, h) for h in devs.values()])
            nxt += 0.2
            time.sleep(max(0, nxt - time.monotonic()))
        if any(p.exitcode != 0 for p in procs):
            raise RuntimeError("A benchmark worker exited unsuccessfully")
        emit("done")
    finally:
        for p in procs:
            if p.is_alive():
                p.terminate()
            if p.pid is not None:
                p.join(timeout=3)


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    check_node()
    os.environ.update(OMP_NUM_THREADS="1", NVIDIA_TF32_OVERRIDE="0", PYTHONDONTWRITEBYTECODE="1")
    with nvml() as lib:
        run(lib)


if __name__ == "__main__":
    main()
