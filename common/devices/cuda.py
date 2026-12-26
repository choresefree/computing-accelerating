"""CUDA timing and math settings shared by the single-GPU and sustained tests."""

import time

import torch


def configure_matmul():
    if hasattr(torch.backends.cuda.matmul, "fp32_precision"):
        torch.backends.cuda.matmul.fp32_precision = "ieee"
    else:
        torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False


def time_operation(operation, warmup=10, repeat=50):
    """Return wall start time and total CUDA seconds for the measured repetitions."""
    for _ in range(warmup):
        operation()
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    timestamp = time.time()
    start.record()
    for _ in range(repeat):
        operation()
    end.record()
    end.synchronize()
    return timestamp, start.elapsed_time(end) / 1000
