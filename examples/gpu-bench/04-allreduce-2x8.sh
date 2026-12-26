#!/bin/sh
# 16-rank AllReduce on two hosts, eight GPUs each.
set -eu
exec sh "$(dirname "$0")/../../benchmarks/runners/torchrun.sh" benchmarks.performance.communication 2 8
