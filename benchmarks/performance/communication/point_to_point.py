"""Measure one-way bandwidth for each ordered pair, one transfer at a time."""

import statistics
from itertools import permutations

import torch
import torch.distributed as dist

from benchmarks.reporting import log


def benchmark_pairs(device, nodes, control):
    rank = dist.get_rank()
    mib = 64
    buf = torch.empty(mib * 2**18, device=device, dtype=torch.float32)
    for src, dst in permutations(range(dist.get_world_size()), 2):

        def transfer(src=src, dst=dst):
            if rank == src:
                dist.send(buf, dst)
            elif rank == dst:
                dist.recv(buf, src)

        buf.fill_(src + 1 if rank == src else 0)
        for _ in range(3):
            transfer()
        torch.cuda.synchronize()
        control.check(rank != dst or (buf[0].item() == src + 1 and buf[-1].item() == src + 1))
        seconds = statistics.median(
            control.measure(transfer, 12, active=rank in (src, dst)) for _ in range(3)
        )
        if rank == 0:
            log(
                "send_recv",
                nodes=nodes,
                src_rank=src,
                dst_rank=dst,
                MiB=mib,
                one_way_GB_s=round(buf.nbytes / seconds / 1e9, 3),
            )
