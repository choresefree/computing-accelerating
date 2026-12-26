"""Check the local GPU allocation before dispatching work."""

import json
import os


def select_device(local_rank, required, *, exact=False):
    import torch

    count = torch.cuda.device_count()
    if count < required or (exact and count != required) or not 0 <= local_rank < required:
        expected = "exactly" if exact else "at least"
        raise RuntimeError(
            f"Expected {expected} {required} visible CUDA devices, got {count} for local rank {local_rank}. "
            "Check the GPU allocation and CUDA_VISIBLE_DEVICES."
        )
    torch.cuda.set_device(local_rank)
    return torch.device("cuda", local_rank)


def check_node():
    if "TARGET_NODE" in os.environ and (
        not os.getenv("ACTUAL_NODE") or os.environ["ACTUAL_NODE"] != os.environ["TARGET_NODE"]
    ):
        raise SystemExit("ACTUAL_NODE must match TARGET_NODE")


def check_gpu_ids(devs, required):
    if len(devs) != required:
        raise RuntimeError(f"Expected {required} distinct GPUs visible to NVML")
    if "TARGET_ID_MAP" in os.environ:
        expected = json.loads(os.environ["TARGET_ID_MAP"])
        if (
            not isinstance(expected, dict)
            or len(expected) != required
            or set(devs) != set(expected.values())
        ):
            raise RuntimeError("Visible GPUs do not match TARGET_ID_MAP")
