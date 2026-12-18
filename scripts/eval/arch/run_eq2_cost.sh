#!/usr/bin/env bash
# EQ2 cost driver (simulation cost per output token): native / zero-delay / nominal (A3 = every weight
# registered, GPU-local FAST model) for Qwen3-30B and OLMoE-1B-7B, batch 1.
# collect.py turns the results into the eq2_cost override (seconds per output
# token split into native, instrumentation overhead and exposed modeled wait).
# Per-token cost uses the total generation time, hence --tpot-method total.
#
# usage: run_eq2_cost.sh [--dry-run|--write-plan|--execute] --out DIR \
#            --model-path qwen3-30b=/path --model-path olmoe-1b-7b=/path [run_matrix options]
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
exec python3 "$HERE/run_matrix.py" --preset eq2 --tpot-method total "$@"
