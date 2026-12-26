"""Measure FP32 AllReduce algorithm and bus bandwidth for each payload size."""

import statistics
from functools import partial

import torch
import torch.distributed as dist

from benchmarks.reporting import log


def benchmark_all_reduce(device, nodes, control):
    size = dist.get_world_size()
    rank = dist.get_rank()
    expected = size * (size + 1) // 2
    for mib in (16, 64, 256, 1024):
        buf = torch.full((mib * 2**18,), rank + 1, device=device, dtype=torch.float32)
        reduce_once = partial(dist.all_reduce, buf)
        reduce_once()
        control.check(buf[0].item() == expected and buf[-1].item() == expected)
        buf.zero_()
        for _ in range(5):
            reduce_once()
        samples = [control.measure(reduce_once, 10) for _ in range(3)]
        if rank == 0:
            seconds = statistics.median(samples)
            alg = buf.nbytes / seconds / 1e9
            log(
                "all_reduce",
                nodes=nodes,
                world=size,
                MiB=mib,
                ms=round(seconds * 1000, 4),
                algbw_GB_s=round(alg, 3),
                busbw_GB_s=round(alg * 2 * (size - 1) / size, 3),
                rounds_ms=[round(v * 1000, 4) for v in samples],
            )
        del reduce_once, buf
