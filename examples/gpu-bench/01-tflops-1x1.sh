#!/bin/sh
# Single GPU compute and VRAM. Adapted from scripts/gpu_specifications.py.
set -eu
exec sh "$(dirname "$0")/../../benchmarks/runners/torchrun.sh" benchmarks.runners.single_gpu 1 1
