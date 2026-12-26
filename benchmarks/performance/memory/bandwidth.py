"""Device-local copy bandwidth, adapted from scripts/gpu_specifications.py."""

import torch

from common.devices.cuda import time_operation


@torch.inference_mode()
def memory_bandwidth_gbs():
    # Each buffer is 256 MiB. Count both reads and writes.
    src = torch.randn(2**26, device="cuda", dtype=torch.float32)
    dst = torch.empty_like(src)
    repeat = 50
    _, seconds = time_operation(lambda: dst.copy_(src), repeat=repeat)
    return 2 * src.numel() * src.element_size() * repeat / seconds / 1e9
