"""Measure synchronized, one-way transfers between host memory and one card."""

import os
import statistics
import time

import torch

from benchmarks.availability.device import first_device
from benchmarks.reporting import log


def copy_bandwidth(dst, src, pinned):
    for _ in range(3):
        dst.copy_(src, non_blocking=pinned)
    torch.cuda.synchronize()
    samples = []
    for _ in range(3):
        start = time.perf_counter()
        for _ in range(10):
            dst.copy_(src, non_blocking=pinned)
        torch.cuda.synchronize()
        samples.append(10 * src.numel() * src.element_size() / (time.perf_counter() - start) / 1e9)
    return round(statistics.median(samples), 3)


def main():
    mode = os.getenv("HOST_MEMORY", "pageable")
    if mode not in ("pageable", "pinned"):
        raise SystemExit("Expected HOST_MEMORY=pageable or pinned")
    pinned = mode == "pinned"
    device, info = first_device()
    size = 64 * 2**20
    src = torch.empty(size, dtype=torch.uint8, pin_memory=pinned).random_(0, 256)
    dst = torch.empty_like(src, pin_memory=pinned)
    buf = torch.empty_like(src, device=device)
    h2d = copy_bandwidth(buf, src, pinned)
    d2h = copy_bandwidth(dst, buf, pinned)
    passed = torch.equal(src, dst)
    log(
        "host_bandwidth",
        **info,
        host_memory=mode,
        MiB=size // 2**20,
        h2d_GB_s=h2d,
        d2h_GB_s=d2h,
        passed=passed,
    )
    if not passed:
        raise RuntimeError("Host-to-device round trip changed the data")


if __name__ == "__main__":
    main()
