"""CPU example adapted from computing-metering@3d2a904. Run alone or with two Gloo ranks."""

import argparse
import os
from datetime import timedelta

import torch
import torch.distributed as dist
from torch import nn


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(3, 3, bias=False)
        self.tied = self.proj

    def forward(self, x, y):
        mask = torch.cat([x[1][:, None].expand(-1, 4), x[3]], 1)
        valid = torch.cat([mask, torch.ones(y.shape[:2], dtype=torch.bool)], 1)
        pos = valid.cumsum(dim=1)
        return (self.tied(y) * pos[:, -1:, None] - y).square()


class Packed(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(3, 3)
        self.tied = self.embed

    def forward(self, x):
        seq = self.tied(x["a"]).masked_scatter((x["a"] == 1).unsqueeze(-1), x["f"])
        valid = x["d"].any(-1)
        return (seq * x["b"].unsqueeze(-1)).sum() + x["c"][valid].sum()


def packed_input(rank, i):
    ids = torch.tensor([[1, 1] + [0] * (4 + i % 3)])
    slots = {
        "a": ids,
        "b": (torch.arange(ids.size(1))[None, :] < 4 + rank).long(),
        "c": torch.ones(1, 2, 2),
        "d": torch.tensor([[[1.0, 1.0], [float(rank), 0.0]]]),
        "e": torch.zeros(1, 1, 2),
        "f": torch.ones(2, 3),
        "g": torch.tensor([[1, 1, 2]]),
    }
    return dict(reversed(list(slots.items()))) if i % 2 else slots


def train(packed):
    net = Packed() if packed else Toy()
    rank = 0
    if dist.is_initialized():
        net = nn.parallel.DistributedDataParallel(net)
        rank = dist.get_rank()
    # One unused forward followed by 35 backward passes crosses the batch boundary.
    for i in range(36):
        if packed:
            loss = net(packed_input(rank, i))
        else:
            x = (
                torch.zeros(1, 3, 8, 8),
                torch.tensor([rank == 0]),
                torch.ones(1, 4, dtype=torch.long),
                torch.arange(4)[None, :] < rank + 1,
            )
            loss = net(x, torch.ones(1, 2, 3)).mean()
        if i:
            loss.backward()
            net.zero_grad()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("layout", choices=("gated", "packed"), nargs="?", default="gated")
    args = parser.parse_args()
    if int(os.getenv("WORLD_SIZE", "1")) > 1:
        dist.init_process_group("gloo", timeout=timedelta(seconds=30))
    try:
        train(args.layout == "packed")
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
