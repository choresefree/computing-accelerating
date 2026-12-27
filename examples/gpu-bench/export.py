"""Emit a self-contained shell command for a training job without a checkout."""

import argparse
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

DEVICE = "benchmarks/availability/device.py"
LAUNCHER = "benchmarks/runners/torchrun.sh"
MATMUL = ["benchmarks/performance/compute/matmul.py", "common/devices/cuda.py"]
SINGLE = [
    DEVICE,
    LAUNCHER,
    *MATMUL,
    "benchmarks/runners/single_gpu.py",
    "benchmarks/performance/memory/bandwidth.py",
]
COMMUNICATION = [
    DEVICE,
    LAUNCHER,
    "benchmarks/availability/topology.py",
    "benchmarks/performance/communication/__main__.py",
    "benchmarks/performance/communication/all_reduce.py",
    "benchmarks/performance/communication/point_to_point.py",
]
# Only bundle named source files. Never include local reports, configuration or binaries.
SOURCES = {
    "01": SINGLE,
    "01b": SINGLE,
    "02": COMMUNICATION,
    "03": COMMUNICATION,
    "04": COMMUNICATION,
    "05": [
        DEVICE,
        *MATMUL,
        "benchmarks/stability/stress/bf16.py",
        "common/devices/nvidia.py",
        "diagnostics/gpu/telemetry.py",
    ],
    "06": ["benchmarks/availability/smi.py"],
    "07": [DEVICE, "benchmarks/performance/memory/host.py"],
    "08": [DEVICE, "benchmarks/performance/compute/train_step.py"],
    "09": ["benchmarks/performance/communication/vendor.py"],
    "10": [DEVICE, "benchmarks/availability/memory.py"],
}


def sources(entry):
    files = {ROOT / path for path in SOURCES[entry.name.split("-")[0]]}
    files.add(ROOT / "benchmarks/reporting.py")
    for path in list(files):
        for parent in path.relative_to(ROOT).parents:
            if parent != Path("."):
                files.add(ROOT / parent / "__init__.py")
    files.add(entry)
    return {str(path.relative_to(ROOT)): path.read_text(encoding="utf-8") for path in sorted(files)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("example", choices=sorted(SOURCES))
    example = parser.parse_args().example
    (entry,) = (p for p in HERE.glob(f"{example}-*") if p.suffix in (".sh", ".py"))
    files = sources(entry)
    command = ["sh" if entry.suffix == ".sh" else "python", str(entry.relative_to(ROOT))]
    print("""#!/bin/sh
set -eu
umask 077
python - <<'PY_GPU_LAUNCH'
import subprocess
import tempfile
from pathlib import Path

files = {""")
    for name, code in files.items():
        print(f"    {name!r}: {code!r},")
    print("""}
with tempfile.TemporaryDirectory(prefix="gpu-bench-") as tmp:
    for name, code in files.items():
        path = Path(tmp) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(code, encoding="utf-8")""")
    print(f"    raise SystemExit(subprocess.call({command!r}, cwd=tmp))")
    print("PY_GPU_LAUNCH")


if __name__ == "__main__":
    main()
