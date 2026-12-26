"""Emit a self-contained shell command for a training job without a checkout."""

import argparse
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def sources(entry):
    # Include only the Python modules needed by this example, never logs or local config.
    paths = ["benchmarks/reporting.py", "benchmarks/availability/device.py"]
    if entry.suffix == ".sh":
        paths.append("benchmarks/runners/torchrun.sh")
    if entry.name.startswith(("01", "05")):
        paths.extend(["benchmarks/performance/compute/matmul.py", "common/devices/cuda.py"])
        if entry.name.startswith("01"):
            paths.extend(
                ["benchmarks/runners/single_gpu.py", "benchmarks/performance/memory/bandwidth.py"]
            )
        else:
            paths.extend(
                [
                    "benchmarks/stability/stress/bf16.py",
                    "common/devices/nvidia.py",
                    "diagnostics/gpu/telemetry.py",
                ]
            )
    else:
        paths.append("benchmarks/availability/topology.py")
        paths.extend(
            "benchmarks/performance/communication/" + name + ".py"
            for name in ("__main__", "all_reduce", "point_to_point")
        )

    files = {ROOT / path for path in paths}
    for path in list(files):
        for parent in path.relative_to(ROOT).parents:
            if parent != Path("."):
                files.add(ROOT / parent / "__init__.py")
    files.add(entry)
    return {str(path.relative_to(ROOT)): path.read_text(encoding="utf-8") for path in sorted(files)}


def main():
    examples = {p.name.split("-")[0]: p for p in HERE.glob("0*-*") if p.suffix in (".sh", ".py")}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("example", choices=sorted(examples))
    entry = examples[parser.parse_args().example]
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
