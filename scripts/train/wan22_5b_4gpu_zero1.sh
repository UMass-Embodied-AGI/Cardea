#!/usr/bin/env bash

set -euo pipefail

echo -e "HOME DIR: \e[31m$HOME\e[0m"

echo -e "Current ENV: \e[31m$CONDA_DEFAULT_ENV\e[0m"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
echo -e "Root DIR: \e[31m$ROOT\e[0m"

cd "$ROOT"

export TORCH_USE_CUDA_DS=0

export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/${USER}/triton}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-/tmp/${USER}/torch_extensions}"
mkdir -p "$TRITON_CACHE_DIR" "$TORCH_EXTENSIONS_DIR"

export TORCH_NCCL_ENABLE_MONITORING=0
export TOKENIZERS_PARALLELISM=false
export HF_HUB_DOWNLOAD_TIMEOUT=30
export WANDB_HTTP_TIMEOUT=60

export HF_ENDPOINT="https://huggingface.co"
export HF_HOME="$HOME/.cache/huggingface"
export HF_TOKEN=""
export WANDB_API_KEY=""

export HYDRA_FULL_ERROR=1
export PYTHONPATH='.'

NUM_PROCESSES=4
PORT=29504

ACCELERATE_CONFIG_FILE="configs/accelerate/gpu4_zero1.yaml"
CONFIG_NAME="${CONFIG_NAME:-wan22_robotwin_joint_visual_gate_3cam384_1e-4.yaml}"

accelerate launch \
        --config_file "$ACCELERATE_CONFIG_FILE" \
        --num_processes "$NUM_PROCESSES" \
        --main_process_port "$PORT" \
        cardea/run.py \
        --config-dir=. \
        --config-name="$CONFIG_NAME" \
        "$@"
