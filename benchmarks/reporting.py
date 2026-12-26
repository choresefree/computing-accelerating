"""Preserve the two line-oriented JSON formats consumed by the training logs."""

import json
import os
import time


def log(kind, **items):
    print("GPU_BENCH " + json.dumps({"test": kind, **items}, ensure_ascii=False), flush=True)


def emit(kind, **items):
    record = {"kind": kind, "ts": time.time(), **items}
    line = ("BENCH60 " + json.dumps(record, separators=(",", ":")) + "\n").encode()
    if len(line) >= 4000:
        raise ValueError("Telemetry record is too long for an atomic write")
    os.write(1, line)
