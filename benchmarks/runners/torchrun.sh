#!/bin/sh
# Launch once per host. The example scripts supply the module and topology.
set -eu
umask 077
module=$1
nodes=$2
gpus=$3
export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1

if [ "$nodes" = 2 ]; then
    node_rank="${NODE_RANK:-${RANK:?missing node rank}}"
    case "$node_rank" in
        0|1) ;;
        *) echo "Expected NODE_RANK=0 or 1" >&2; exit 2 ;;
    esac
    host="${MASTER_ADDR:?missing master address}"
    port="${MASTER_PORT:?missing master port}"
    export NCCL_DEBUG="${NCCL_DEBUG:-WARN}" NCCL_DEBUG_SUBSYS="${NCCL_DEBUG_SUBSYS:-INIT,NET,GRAPH}"
else
    node_rank=0
    host=127.0.0.1
    port="${MASTER_PORT:-29500}"
    export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-lo}"
fi

cd "$(dirname "$0")/../.."
exec python -m torch.distributed.run --nnodes "$nodes" --nproc-per-node "$gpus" \
    --node-rank "$node_rank" --rdzv-backend static --master-addr "$host" \
    --master-port "$port" --max-restarts 0 --module "$module"
