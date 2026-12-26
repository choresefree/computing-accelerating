"""Check rank placement before measuring intra- or inter-node communication."""

from pathlib import Path

import torch
import torch.distributed as dist


def check_placement(device, nodes, per_host):
    # Exchange boot IDs in memory only. Hostnames may identify containers instead.
    boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip().encode()
    if len(boot) != 36:
        raise RuntimeError("Linux boot ID unavailable")

    local_id = torch.tensor(list(boot), device=device, dtype=torch.uint8)
    gathered = [torch.empty_like(local_id) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, local_id)
    hosts = [bytes(item.tolist()) for item in gathered]
    if len(set(hosts)) != nodes or any(
        len(set(hosts[i : i + per_host])) != 1 for i in range(0, len(hosts), per_host)
    ):
        raise RuntimeError(
            "Physical host count does not match the requested topology. Check Pod placement."
        )
