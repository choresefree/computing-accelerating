#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."
exec python -B -m benchmarks.performance.communication.vendor
