"""Time complete training steps on a fixed batch without a dataset or checkpoint."""

import math
import statistics
import time

import torch
from torch import nn

from benchmarks.availability.device import first_device
from benchmarks.reporting import log


def main():
    device, info = first_device()
    torch.manual_seed(42)
    batch = 256
    model = nn.Sequential(nn.Linear(1024, 2048), nn.ReLU(), nn.Linear(2048, 1024)).to(device)
    x = torch.randn(batch, 1024).to(device)
    labels = torch.randint(1024, (batch,)).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)

    def step():
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(model(x), labels)
        loss.backward()
        optimizer.step()
        return loss.detach()

    for _ in range(5):
        step()
    torch.cuda.synchronize()
    initial = model[0].weight.detach().cpu().clone()
    torch.cuda.reset_peak_memory_stats()
    durations = []
    for _ in range(30):
        start = time.perf_counter()
        loss = step()
        torch.cuda.synchronize()
        durations.append((time.perf_counter() - start) * 1000)

    allocated = torch.cuda.max_memory_allocated()
    reserved = torch.cuda.max_memory_reserved()
    final = model[0].weight.detach().cpu()
    loss = loss.item()
    if not math.isfinite(loss) or not torch.isfinite(final).all() or torch.equal(initial, final):
        raise RuntimeError("Expected finite loss and a finite, updated weight matrix")
    log(
        "train_step",
        **info,
        workload="mlp_1024_2048_1024",
        dtype="float32",
        batch_size=batch,
        steps=len(durations),
        loss=loss,
        step_p50_ms=round(statistics.median(durations), 3),
        step_p95_ms=round(statistics.quantiles(durations, n=100, method="inclusive")[94], 3),
        samples_per_second=round(1000 * batch * len(durations) / sum(durations), 2),
        peak_allocated_MiB=round(allocated / 2**20, 2),
        peak_reserved_MiB=round(reserved / 2**20, 2),
    )


if __name__ == "__main__":
    main()
