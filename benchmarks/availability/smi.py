"""Check the inventory reported by NVIDIA SMI or T-Head PPU-SMI."""

import csv
import os
import shutil
import subprocess

from benchmarks.reporting import log

TOOLS = {"gpu": "nvidia-smi", "ppu": "ppu-smi"}


def inventory(kind):
    tool = TOOLS[kind]
    fields = "index,name,driver_version,memory.total,memory.used"
    output = subprocess.check_output(
        [tool, f"--query-{kind}={fields}", "--format=csv,noheader,nounits"],
        text=True,
        timeout=30,
    )
    devices = []
    for row in csv.reader(output.splitlines(), skipinitialspace=True):
        if not row:
            continue
        index, name, driver, total, used = (cell.strip() for cell in row)
        devices.append(
            {
                "smi_index": int(index),
                "model": name,
                "driver": driver,
                "total_MiB": int(total) if total.isdecimal() else None,
                "used_MiB": int(used) if used.isdecimal() else None,
            }
        )
    return devices


def main():
    kind = os.getenv("ACCELERATOR")
    if not kind:
        available = [key for key, tool in TOOLS.items() if shutil.which(tool)]
        if len(available) != 1:
            raise SystemExit("Install one SMI tool or select ACCELERATOR=gpu or ppu explicitly")
        kind = available[0]
    if kind not in TOOLS:
        raise SystemExit("Expected ACCELERATOR=gpu or ppu")
    expected = int(os.environ["DEVICE_COUNT"]) if "DEVICE_COUNT" in os.environ else None
    devices = inventory(kind)
    count = len(devices)
    passed = count > 0 and len({d["smi_index"] for d in devices}) == count
    passed = passed and (expected is None or count == expected)
    log(
        "device_check",
        accelerator=kind,
        count=count,
        expected=expected,
        devices=devices,
        passed=passed,
    )
    if not passed:
        raise SystemExit("Check SMI visibility, device indices and DEVICE_COUNT")


if __name__ == "__main__":
    main()
