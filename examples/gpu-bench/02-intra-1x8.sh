#!/bin/sh
# Intra-node NCCL send/recv, then 8-rank AllReduce.
set -eu
exec sh "$(dirname "$0")/../../benchmarks/runners/torchrun.sh" benchmarks.performance.communication 1 8
