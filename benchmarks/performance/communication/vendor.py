"""Run one single-node collective using a local nccl-tests or pccl-tests build."""

import math
import os
import subprocess
from pathlib import Path

from benchmarks.reporting import log


def parse_results(output, backend, collective, devices):
    """Validate the complete default table before publishing any measurements."""
    other = "pccl" if backend == "nccl" else "nccl"
    if f"{other}-tests version" in output.lower():
        raise ValueError("The tests binary does not match COMM_BACKEND")
    sizes = (16, 32, 64, 128)
    rows = [line.split() for line in output.splitlines() if line.lstrip()[:1].isdigit()]
    if len(rows) != len(sizes) or "FAILED" in output:
        raise ValueError("Expected four successful benchmark rows")

    # Gather and scatter report a per-rank count. NCCL aligns each shard to 16 bytes.
    shards = 1 if collective == "all_reduce" else devices
    redops = ("none", "null") if collective == "all_gather" else ("sum",)
    results = []
    for mib, row in zip(sizes, rows):
        count = (mib << 20) // (4 * shards)
        if backend == "nccl" and collective != "all_reduce":
            count -= count % 4
        size = count * 4 * shards
        if (
            len(row) != 13
            or row[:3] != [str(size), str(count), "float"]
            or row[3] not in redops
            or row[4] != "-1"
        ):
            raise ValueError(f"Unexpected benchmark format at {mib} MiB")
        for mode, start in (("out-of-place", 5), ("in-place", 9)):
            try:
                us, alg, bus = map(float, row[start : start + 3])
                wrong = int(row[start + 3])
            except ValueError:
                raise ValueError(f"Invalid {mode} measurement at {mib} MiB") from None
            if wrong or not all(math.isfinite(v) and v > 0 for v in (us, alg, bus)):
                raise ValueError(f"Failed {mode} measurement at {mib} MiB (#wrong={wrong})")
            results.append(
                {
                    "MiB": mib,
                    "size_bytes": size,
                    "mode": mode,
                    "time_us": us,
                    "algbw_GB_s": alg,
                    "busbw_GB_s": bus,
                    "wrong": wrong,
                }
            )
    return results


def run():
    backend = os.getenv("COMM_BACKEND")
    collective = os.getenv("COLLECTIVE", "all_reduce")
    devices = int(os.getenv("DEVICE_COUNT", "0"))
    directory = os.getenv("TESTS_BIN")
    if backend not in ("nccl", "pccl"):
        raise ValueError("Set COMM_BACKEND to nccl or pccl")
    if collective not in ("all_reduce", "all_gather", "reduce_scatter"):
        raise ValueError("Set COLLECTIVE to all_reduce, all_gather or reduce_scatter")
    if devices < 2:
        raise ValueError("Set DEVICE_COUNT to at least 2")
    if not directory or not Path(directory).is_absolute():
        raise ValueError("Set TESTS_BIN to the absolute path of the compiled tests directory")

    binary = Path(directory) / f"{collective}_perf"
    command = [str(binary), "-g", str(devices), "-b", "16M", "-e", "128M", "-f", "2"]
    command.extend(["-d", "float", "-c", "1"])
    # Keep a single local group in the child while preserving assigned device masks.
    env = dict(
        os.environ,
        RANK="0",
        WORLD_SIZE="1",
        LOCAL_RANK="0",
        LOCAL_WORLD_SIZE="1",
        NCCL_TESTS_COMM_RANK="0",
        NCCL_TESTS_COMM_NRANKS="1",
        NCCL_TESTS_COMM_LOCAL_RANK="0",
    )
    for key in ("NCCL_COMM_ID", "PCCL_COMM_ID", "NCCL_TESTS_SPLIT", "NCCL_TESTS_SPLIT_MASK"):
        env.pop(key, None)
    # Native diagnostics include hostnames and device IDs. Only forward parsed numbers.
    output = subprocess.check_output(
        command, env=env, stderr=subprocess.PIPE, text=True, errors="replace", timeout=180
    )
    for row in parse_results(output, backend, collective, devices):
        log(
            "vendor_collective",
            backend=backend,
            collective=collective,
            nodes=1,
            world=devices,
            dtype="float32",
            **row,
        )


if __name__ == "__main__":
    run()
