"""NCCL benchmarks for torchrun jobs with 1×8, 2×1 or 2×8 GPUs."""

import os
import time
from datetime import timedelta

import torch
import torch.distributed as dist

from benchmarks.availability.device import select_device
from benchmarks.availability.topology import check_placement
from benchmarks.performance.communication.all_reduce import benchmark_all_reduce
from benchmarks.performance.communication.point_to_point import benchmark_pairs
from benchmarks.reporting import log


class RankControl:
    """Coordinate all ranks without including synchronization in the timings."""

    def __init__(self, device, nodes):
        # Keep control traffic on the CPU while local GPU pairs use NCCL.
        self.group = (
            dist.new_group(backend="gloo", timeout=timedelta(seconds=150)) if nodes == 1 else None
        )
        control_device = "cpu" if nodes == 1 else device
        self.elapsed = torch.empty(1, device=control_device, dtype=torch.float64)
        self.ok = torch.empty(1, device=control_device, dtype=torch.int32)

    def check(self, passed):
        self.ok.fill_(int(passed))
        dist.all_reduce(self.ok, op=dist.ReduceOp.MIN, group=self.group)
        if self.ok.item() != 1:
            raise RuntimeError("Unexpected communication result")

    def measure(self, op, reps, active=True):
        dist.barrier(group=self.group)
        torch.cuda.synchronize()
        start = time.perf_counter()
        if active:
            for _ in range(reps):
                op()
            torch.cuda.synchronize()
        # Use the slowest participating rank, including both ends of a transfer.
        duration = (time.perf_counter() - start) / reps if active else 0.0
        self.elapsed.fill_(duration)
        dist.all_reduce(self.elapsed, op=dist.ReduceOp.MAX, group=self.group)
        return self.elapsed.item()


def run():
    local = int(os.environ["LOCAL_RANK"])
    size = int(os.environ["WORLD_SIZE"])
    per_host = int(os.environ["LOCAL_WORLD_SIZE"])
    if (size, per_host) not in {(8, 8), (2, 1), (16, 8)}:
        raise ValueError("Expected 1x8, 2x1 or 2x8 ranks")
    nodes = size // per_host
    device = select_device(local, per_host)
    dist.init_process_group("nccl", timeout=timedelta(seconds=180))
    try:
        check_placement(device, nodes, per_host)
        if local == 0:
            log(
                "config",
                node_rank=dist.get_rank() // per_host,
                nodes=nodes,
                gpus_per_node=per_host,
                model=torch.cuda.get_device_name(local),
                torch=torch.__version__,
                cuda=torch.version.cuda,
                backend=dist.get_backend(),
                dtype="float32",
            )
        control = RankControl(device, nodes)
        if nodes == 1 or per_host == 1:
            benchmark_pairs(device, nodes, control)
        benchmark_all_reduce(device, nodes, control)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    run()
