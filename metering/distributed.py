"""Validate the parallel layout and sum per-rank token counts, keeping one model size."""

import json
import os
import time

import torch
import torch.distributed as dist

from .probe import Unsupported


def replica_counts(model, params):
    """Validate model ownership before counting a single copy of its parameters."""
    world = dist.get_world_size() if dist.is_initialized() else 1
    for key in ("WORLD_SIZE", "TRAIN_OBS_WORLD_SIZE"):
        if os.getenv(key, str(world)) != str(world):
            raise Unsupported("world size does not match the job")

    # FSDP2 DTensors expose global shapes only for the layouts supported here.
    sharded = [p for p in params if hasattr(p, "placements")]
    if sharded:
        from torch.distributed.fsdp import FSDPModule
        from torch.distributed.tensor import DTensor, Replicate, Shard

        if not isinstance(model, FSDPModule) or any(
            not isinstance(p, DTensor)
            or p.device_mesh.ndim != 1
            or p.device_mesh.size() != world
            or len(p.placements) != 1
            or not isinstance(p.placements[0], (Shard, Replicate))
            for p in sharded
        ):
            raise Unsupported("unsupported mesh")
    if isinstance(model, torch.nn.DataParallel) or any(
        p.is_meta
        or hasattr(p, "ds_id")
        or getattr(p, "_is_flat_param", False)
        or isinstance(p, torch.nn.parameter.UninitializedParameter)
        for p in params
    ):
        raise Unsupported("unmaterialized or sharded parameters")
    if world == 1:
        return None
    if not sharded and not (
        isinstance(model, torch.nn.parallel.DistributedDataParallel)
        and model.process_group is dist.group.WORLD
    ):
        raise Unsupported("expected full-world data parallelism")
    return ReplicaCounts()


class ReplicaCounts:
    """Exchange cumulative snapshots without adding any training collectives."""

    def __init__(self):
        self.rank = dist.get_rank()
        self.keys = [str(i) for i in range(dist.get_world_size())]
        restart = os.getenv("TORCHELASTIC_RESTART_COUNT", "0")
        store = dist.distributed_c10d._get_default_store()
        self.store = dist.PrefixStore("accelerating-metering/" + restart, store)
        self.seq = 0

    def collect(self, counts, signature, final):
        self.seq += 1
        self.store.set(str(self.rank), json.dumps([self.seq, final, signature, counts]))
        if self.rank:
            return None
        # A missed hook must never block a backward pass. Wait only at exit.
        until = time.monotonic() + (3 if final else 0)
        while True:
            if self.store.check(self.keys):
                rows = [json.loads(v) for v in self.store.multi_get(self.keys)]
                if all(done or (not final and seq >= self.seq) for seq, done, _, _ in rows):
                    if any(row[2] != signature for row in rows):
                        raise Unsupported("inconsistent replica metadata")
                    return list(map(sum, zip(*(r[3] for r in rows))))
            if time.monotonic() >= until:
                if final:
                    raise Unsupported("incomplete DDP counters")
                self.seq -= 1
                return None
            time.sleep(0.05)
