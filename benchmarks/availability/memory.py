"""Check only a bounded allocation owned by this process, using host-side comparisons."""

import torch

from benchmarks.availability.device import first_device
from benchmarks.reporting import log


def main():
    device, info = first_device()
    words = 64 * 2**20
    buf = torch.empty(words, device=device, dtype=torch.int32)
    mismatches = {}
    # 0xffffffff and 0xaaaaaaaa are negative in signed int32.
    for value in (0, -1, 0x55555555, -0x55555556):
        buf.fill_(value)
        mismatches[f"{value & 0xFFFFFFFF:08x}"] = torch.count_nonzero(buf.cpu() != value).item()

    # Adjacent words must also retain distinct data after a full write pass.
    offsets = torch.arange(words, dtype=torch.int32)
    buf.copy_(offsets)
    mismatches["offset"] = torch.count_nonzero(buf.cpu() != offsets).item()
    passed = not any(mismatches.values())
    log(
        "memory_check",
        **info,
        MiB=buf.numel() * buf.element_size() // 2**20,
        mismatched_words=mismatches,
        passed=passed,
    )
    if not passed:
        raise RuntimeError("Device memory readback failed")


if __name__ == "__main__":
    main()
