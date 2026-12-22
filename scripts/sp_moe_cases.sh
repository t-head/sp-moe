#!/usr/bin/env bash
# Shared by the four SP MoE runners. Each test runner supplies its own operator name.

build_boundary_csv() {
    # Sample each center and its neighbors, excluding the default sweep.
    local world_size=$1
    local centers=("${DECODE_TOKENS_PER_RANK[@]}" 96)
    # DSV4.1-Flash EP32 switches from M96 to M128 above 80 rows per expert.
    if (( world_size == 32 )); then centers+=(160); fi
    local -A normal=() selected=()
    local center delta value
    for value in "${DECODE_TOKENS_PER_RANK[@]}"; do normal[$value]=1; done
    for center in "${centers[@]}"; do
        for delta in -1 0 1; do
            value=$(( center + delta ))
            if (( value >= 0 && value <= DECODE_MAX_TOKENS_PER_RANK )) && [[ -z "${normal[$value]:-}" ]]; then
                selected[$value]=1
            fi
        done
    done
    local values=()
    for (( value=0; value<=DECODE_MAX_TOKENS_PER_RANK; value++ )); do
        [[ -n "${selected[$value]:-}" ]] && values+=("$value")
    done
    REPLY=$(IFS=,; echo "${values[*]}")
}

build_asym_vectors() {
    local world_size=$1
    if (( world_size < 2 )); then REPLY=""; return; fi
    local vectors=() vector=() points=()
    local -A seen=()
    local rank pivot kind offset csv value
    # The all-zero input is a boundary case. Start with a single active
    # rank and two tokens to exercise the small-token dispatch path.
    local kinds=(two_tokens alternating_zero_max alternating_max_zero alternating_zero_one alternating_one_zero skew reverse_skew ramp reverse_ramp)
    for kind in "${kinds[@]}"; do
        vector=()
        for (( rank=0; rank<world_size; rank++ )); do
            case "$kind" in
                two_tokens) value=$(( rank == 0 ? 2 : 0 )) ;;
                alternating_zero_max) value=$(( rank % 2 == 0 ? 0 : DECODE_MAX_TOKENS_PER_RANK )) ;;
                alternating_max_zero) value=$(( rank % 2 == 0 ? DECODE_MAX_TOKENS_PER_RANK : 0 )) ;;
                alternating_zero_one) value=$(( rank % 2 )) ;;
                alternating_one_zero) value=$(( 1 - rank % 2 )) ;;
                skew) value=$(( rank < world_size / 2 ? 1 : DECODE_MAX_TOKENS_PER_RANK )) ;;
                reverse_skew) value=$(( rank < world_size / 2 ? DECODE_MAX_TOKENS_PER_RANK : 1 )) ;;
                ramp) value=${DECODE_TOKENS_PER_RANK[$(( rank % ${#DECODE_TOKENS_PER_RANK[@]} ))]} ;;
                reverse_ramp) value=${DECODE_TOKENS_PER_RANK[$(( (${#DECODE_TOKENS_PER_RANK[@]} - 1 - rank % ${#DECODE_TOKENS_PER_RANK[@]}) ))]} ;;
            esac
            vector+=("$value")
        done
        csv=$(IFS=,; echo "${vector[*]}")
        if [[ -z "${seen[$csv]:-}" ]]; then vectors+=("$csv"); seen[$csv]=1; fi
    done
    for (( pivot=0; pivot<world_size; pivot++ )); do
        for kind in one_active one_idle; do
            vector=()
            for (( rank=0; rank<world_size; rank++ )); do
                if [[ "$kind" == "one_active" ]]; then
                    value=$(( rank == pivot ? DECODE_MAX_TOKENS_PER_RANK : 0 ))
                else
                    value=$(( rank == pivot ? 0 : DECODE_MAX_TOKENS_PER_RANK ))
                fi
                vector+=("$value")
            done
            csv=$(IFS=,; echo "${vector[*]}")
            if [[ -z "${seen[$csv]:-}" ]]; then vectors+=("$csv"); seen[$csv]=1; fi
        done
    done
    # Every rank holds a boundary value; cycle through all boundary centers
    # and their neighbors, including zero and the per-rank capacity.
    local boundary_begin=${#vectors[@]}
    local -A boundary_values=()
    IFS=',' read -ra points <<<"$2"
    for value in "${points[@]}" "${DECODE_TOKENS_PER_RANK[@]}"; do boundary_values[$value]=1; done
    points=()
    for (( value=0; value<=DECODE_MAX_TOKENS_PER_RANK; value++ )); do
        [[ -n "${boundary_values[$value]:-}" ]] && points+=("$value")
    done
    for (( offset=0; offset<${#points[@]}; offset+=world_size )); do
        vector=()
        for (( rank=0; rank<world_size; rank++ )); do
            vector+=("${points[$(( (offset + rank) % ${#points[@]} ))]}")
        done
        csv=$(IFS=,; echo "${vector[*]}")
        if [[ -z "${seen[$csv]:-}" ]]; then vectors+=("$csv"); seen[$csv]=1; fi
    done
    # Keep about half of the unique cases, sampled across core patterns and
    # boundary combinations. Preserve every boundary combination when it fits.
    local original_count=${#vectors[@]}
    local target_count=$(( (original_count + 1) / 2 ))
    local boundary_count=$(( original_count - boundary_begin ))
    local keep_boundary=$boundary_count
    if (( keep_boundary > target_count / 2 )); then keep_boundary=$(( target_count / 2 )); fi
    local keep_core=$(( target_count - keep_boundary ))
    local reduced=() index selected
    for (( selected=0; selected<keep_core; selected++ )); do
        if (( keep_core > 1 )); then index=$(( selected * (boundary_begin - 1) / (keep_core - 1) )); else index=0; fi
        reduced+=("${vectors[$index]}")
    done
    for (( selected=0; selected<keep_boundary; selected++ )); do
        if (( keep_boundary > 1 )); then index=$(( boundary_begin + selected * (boundary_count - 1) / (keep_boundary - 1) )); else index=$boundary_begin; fi
        reduced+=("${vectors[$index]}")
    done
    REPLY=$(IFS=';'; echo "${reduced[*]}")
    # Alternate the two largest decode sizes, then pair each with a short receiver.
    local busy=("${DECODE_TOKENS_PER_RANK[@]: -2}") receivers=(0 1 16) size
    if [[ $operator == sp_moe* ]]; then receivers+=(2 3); fi
    vector=()
    for (( rank=0; rank<world_size; rank++ )); do
        vector+=("${busy[rank % 2]}")
    done
    REPLY+=";$(IFS=,; echo "${vector[*]}")"
    local pairs=() pair
    for size in "${busy[@]}"; do
        for value in "${receivers[@]}"; do pairs+=("$value/$size"); done
    done
    # Exercise both directions of a large rank imbalance in all four operators.
    pairs+=(1/248 248/1 1/255 255/1 256/1)
    for pair in "${pairs[@]}"; do
        csv=${pair%/*}
        size=${pair#*/}
        for (( rank=1; rank<world_size; rank++ )); do csv+=",$size"; done
        if [[ ";$REPLY;" != *";$csv;"* ]]; then REPLY+=";$csv"; fi
    done
}

run_sp_moe() {
    local operator=$1
    shift
    local stage=${1:-}
    if (( $# )); then shift; fi

    if [[ $stage == --list-test-models ]]; then
        printf '%s\n' dsv4.1-flash
        return
    fi

    local world_size=$(( ${SP_MOE_NUM_NODES:-1} * ${SP_MOE_NPROC_PER_NODE:-8} ))
    if [[ $stage == --print-case-plan ]]; then
        [[ $# == 1 && $1 =~ ^[1-9][0-9]*$ ]] || return 2
        world_size=$1
    fi
    if [[ $operator == sp_moe || $operator == sp_moe_se ]]; then
        if (( world_size != 8 && world_size != 16 )); then
            echo 'W4A8 tests require EP8 or EP16' >&2
            return 2
        fi
    fi

    # Reject a different model before creating a distributed rendezvous.
    local -a options=("$@")
    local i model
    for (( i=0; i<${#options[@]}; ++i )); do
        case ${options[i]} in
            --model) model=${options[i+1]:-} ;;
            --model=*) model=${options[i]#*=} ;;
            *) continue ;;
        esac
        if [[ $model != dsv4.1-flash ]]; then
            echo 'SP MoE tests require --model dsv4.1-flash' >&2
            return 2
        fi
    done

    if [[ $stage == test || $stage == --print-case-plan ]]; then
        local DECODE_TOKENS_PER_RANK=(1 2 4 8 16 32 64 128 192 256)
        local DECODE_MAX_TOKENS_PER_RANK=${DECODE_TOKENS_PER_RANK[-1]}
        local REPLY boundary_csv
        build_boundary_csv "$world_size"
        boundary_csv=$REPLY
        build_asym_vectors "$world_size" "$boundary_csv"
        local plan=("$(IFS=,; echo "${DECODE_TOKENS_PER_RANK[*]}")" "$boundary_csv" "$REPLY")
        if [[ $stage == --print-case-plan ]]; then
            printf '%s\n' "${plan[@]}"
            return
        fi
        set -- --case-plan "${plan[@]}" "$@"
    fi

    local entry
    case "$stage" in
        test) entry=tests/test_${operator}.py ;;
        readiness) entry=tests/test_${operator}_readiness.py ;;
        bench) entry=benchmarks/benchmark_${operator}.py ;;
        *) echo "Usage: bash scripts/$(basename "$0") {test|readiness|bench} [ARGS...]" >&2; return 2 ;;
    esac

    local -a rendezvous launcher=(-m torch.distributed.run)
    cd "$(dirname "$0")/.."
    export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
    if [[ ${SP_MOE_NUM_NODES:-1} == 1 ]]; then
        export GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-lo}
        rendezvous=(--standalone)
    else
        rendezvous=(--nnodes="$SP_MOE_NUM_NODES" --node-rank="${SP_MOE_NODE_RANK:?set the node rank}"
                    --master-addr="${MASTER_ADDR:?set the rendezvous address}"
                    --master-port="${MASTER_PORT:-29500}")
        # Static torchrun hosts the rendezvous store on node 0. Keep a handle
        # to that same server until all agents have returned from their exit
        # barrier. A worker-level barrier cannot order agent shutdown.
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
}
