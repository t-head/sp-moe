#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
stage=${1:-bench}
shift || true
case "$stage" in
    test) entry=tests/test_fp8_sp_moe_se.py ;;
    bench) entry=benchmarks/benchmark_fp8_sp_moe_se.py ;;
    *) echo "Usage: bash scripts/run_fp8_se.sh {test|bench} [ARGS...]" >&2; exit 2 ;;
esac

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
declare -a rendezvous launcher=(-m torch.distributed.run)
if [[ ${SP_MOE_NUM_NODES:-1} == 1 ]]; then
    export GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-lo}
    rendezvous=(--standalone)
else
    rendezvous=(--nnodes="$SP_MOE_NUM_NODES" --node-rank="${SP_MOE_NODE_RANK:?set the node rank}"
                --master-addr="${MASTER_ADDR:?set the rendezvous address}"
                --master-port="${MASTER_PORT:-29500}")
    launcher=(-c '
import os
from torch.distributed import TCPStore
from torch.distributed.run import main

rank = int(os.environ["SP_MOE_NODE_RANK"])
nodes = int(os.environ["SP_MOE_NUM_NODES"])
store = TCPStore(os.environ["MASTER_ADDR"], int(os.getenv("MASTER_PORT") or 29500),
                 is_master=rank == 0, wait_for_workers=False, multi_tenant=True)
main()
if rank == 0:
    store.wait([f"sp_moe/exit/{i}" for i in range(1, nodes)])
else:
    store.set(f"sp_moe/exit/{rank}", "done")
')
fi
exec "${SP_MOE_PYTHON_BIN:-python}" "${launcher[@]}" \
    "${rendezvous[@]}" --nproc-per-node="${SP_MOE_NPROC_PER_NODE:-8}" "$entry" "$@"
