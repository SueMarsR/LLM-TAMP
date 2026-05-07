#!/usr/bin/env bash
# run_local.sh — run LLM3-TAMP with local vLLM.
#
# Requires:
#   1. The 'llm3-tamp' conda env (run setup_llm3.sh first)
#   2. Local vLLM server running at $VLLM_BASE_URL (default: http://localhost:8000/v1)
#      serving dganochenko/llama-3-8b-chat.
#      Start it with:  bash ../../start_vllm.sh
#
# Usage:
#   bash run_local.sh [--env easy_box_small_basket] [--planner llm_backtrack]

set -e

# ---- Configuration ----
VLLM_BASE_URL="${VLLM_BASE_URL:-http://localhost:8000/v1}"
VLLM_MODEL="${VLLM_MODEL:-dganochenko/llama-3-8b-chat}"
ENV_CFG="${ENV_CFG:-easy_box_small_basket}"
PLANNER_CFG="${PLANNER_CFG:-llm_backtrack}"
MAX_LLM_CALLS="${MAX_LLM_CALLS:-10}"
# -----------------------

while [[ $# -gt 0 ]]; do
    case $1 in
        --env)            ENV_CFG="$2";       shift 2 ;;
        --planner)        PLANNER_CFG="$2";   shift 2 ;;
        --max_llm_calls)  MAX_LLM_CALLS="$2"; shift 2 ;;
        *)                echo "Unknown arg: $1"; exit 1 ;;
    esac
done

echo "=== LLM3-TAMP — local vLLM run ==="
echo "  vLLM URL   : $VLLM_BASE_URL"
echo "  LLM model  : $VLLM_MODEL"
echo "  env        : $ENV_CFG"
echo "  planner    : $PLANNER_CFG"

export VLLM_BASE_URL
export VLLM_MODEL

conda run -n llm3-tamp --no-capture-output \
    python main.py \
        --config-name llm_tamp_local \
        env="$ENV_CFG" \
        planner="$PLANNER_CFG" \
        max_llm_calls="$MAX_LLM_CALLS" \
        use_gui=False \
        play_traj=False
