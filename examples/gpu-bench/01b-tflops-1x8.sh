#!/bin/sh
# One independent benchmark per GPU. Adapted from scripts/gpu_specifications.py.
set -eu
exec sh "$(dirname "$0")/../../benchmarks/runners/torchrun.sh" benchmarks.runners.single_gpu 1 8
