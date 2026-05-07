#!/usr/bin/env bash
# setup_llm3.sh — create the 'llm3-tamp' conda env for the LLM3-TAMP baseline.
#
# Installs:
#   pybullet-planning (PyBullet motion planning)
#   openai>=1.0 (modern SDK, OpenAI-compatible with local vLLM)
#   hydra-core, pyyaml (config management)
#   numpy, retry, httpx, termcolor, IPython
#
# No API key required: VLLM_BASE_URL env var routes all calls to local vLLM.
#
# Usage:
#   bash setup_llm3.sh

set -e

ENV_NAME="llm3-tamp"

echo "=== Creating conda env: $ENV_NAME (Python 3.10) ==="
conda create -n "$ENV_NAME" python=3.10 -y

echo "=== Installing pip packages ==="
conda run -n "$ENV_NAME" pip install \
    "pybullet-planning" \
    "pybullet" \
    "numpy<2.0" \
    "openai>=1.0" \
    "hydra-core>=1.3" \
    "pyyaml" \
    "retry" \
    "httpx" \
    "termcolor" \
    "IPython"

echo ""
echo "=== Setup complete ==="
echo "Activate with:  conda activate $ENV_NAME"
echo "Run experiment: bash run_local.sh"
