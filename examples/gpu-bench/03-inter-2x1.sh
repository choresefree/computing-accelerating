#!/bin/sh
# Inter-node NCCL send/recv and AllReduce. Use one GPU on each of two hosts.
set -eu
exec sh "$(dirname "$0")/../../benchmarks/runners/torchrun.sh" benchmarks.performance.communication 2 1
