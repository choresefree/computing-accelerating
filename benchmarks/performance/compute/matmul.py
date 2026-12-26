"""Dense FP32 and BF16 GEMM, adapted from scripts/gpu_specifications.py."""

import torch

from benchmarks.performance.compute import MATRIX_N
from common.devices.cuda import time_operation


def buffers(dtype):
    a = torch.randn(MATRIX_N, MATRIX_N, device="cuda", dtype=dtype)
    return a, torch.randn_like(a), torch.empty_like(a)


def tflops(steps, seconds):
    return 2 * MATRIX_N**3 * steps / seconds / 1e12


@torch.inference_mode()
def measure_matmul(arrays):
    a, b, out = arrays
    repeat = 50
    start, seconds = time_operation(lambda: torch.mm(a, b, out=out), repeat=repeat)
    return {"start": start, "seconds": seconds, "tflops": tflops(repeat, seconds)}
