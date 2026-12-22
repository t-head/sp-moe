#!/usr/bin/env bash
set -euo pipefail

source "$(dirname "$0")/sp_moe_cases.sh"
run_sp_moe fp4_sp_moe_se "$@"
