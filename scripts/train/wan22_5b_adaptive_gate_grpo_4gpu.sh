#!/usr/bin/env bash

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

export TOKENIZERS_PARALLELISM=false
export HYDRA_FULL_ERROR=1
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export WAN22_ADAPTIVE_GATE_GRPO_ISOLATE_GPU=1
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/${USER}/triton}"
export WARP_CACHE_PATH="${WARP_CACHE_PATH:-/tmp/${USER}/warp}"
export ROBOTWIN_CUROBO_FAST="${ROBOTWIN_CUROBO_FAST:-1}"
export ROBOTWIN_CUROBO_SKIP_BATCH_PLANNER="${ROBOTWIN_CUROBO_SKIP_BATCH_PLANNER:-1}"
mkdir -p "$TRITON_CACHE_DIR" "$WARP_CACHE_PATH"

NVIDIA_VULKAN_ICD="/usr/share/vulkan/icd.d/nvidia_icd.x86_64.json"
if [[ ! -f "$NVIDIA_VULKAN_ICD" ]]; then
    echo "NVIDIA Vulkan ICD not found: $NVIDIA_VULKAN_ICD" >&2
    exit 1
fi
export VK_ICD_FILENAMES="$NVIDIA_VULKAN_ICD"

CONFIG_NAME="${CONFIG_NAME:-wan22_robotwin_gate_chunkwise_grpo_logmul_s32_r8_p2.yaml}"
NPROC="${NPROC:-4}"
NNODES="${NNODES:-1}"
NODE_RANK="${NODE_RANK:-0}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-19017}"
ROBOTWIN_TASK="${ROBOTWIN_TASK:-hanging_mug}"
NUM_CHUNKS="${NUM_CHUNKS:-12}"
WANDB="${WANDB:-true}"
if [[ "$WANDB" == "1" ]]; then
    WANDB=true
elif [[ "$WANDB" == "0" ]]; then
    WANDB=false
fi

EXTRA_ARGS=()
if [[ "${1:-}" == "--smoke" ]]; then
    shift
    NPROC=1
    NNODES=1
    NODE_RANK=0
    EXTRA_ARGS+=(
        grpo.num_generations=2
        grpo.num_env_seeds=2
        grpo.max_train_steps=1
        rollout.num_chunks=29
        rollout.rollout_workers=2
        rollout.scene_pool_mode=static
        rollout.max_denoise_batch=2
        evaluation.num_seeds=0
        debug=true
        wandb.enabled=false
    )
fi
if [[ -n "${BACKBONE_CHECKPOINT:-}" ]]; then
    EXTRA_ARGS+=("train.backbone_checkpoint=${BACKBONE_CHECKPOINT}")
fi

torchrun \
    --nnodes="$NNODES" \
    --node-rank="$NODE_RANK" \
    --nproc-per-node="$NPROC" \
    --master-addr="$MASTER_ADDR" \
    --master-port="$MASTER_PORT" \
    cardea/run.py \
    --config-name="$CONFIG_NAME" \
    "rollout.robotwin_tasks=$ROBOTWIN_TASK" \
    "rollout.num_chunks=$NUM_CHUNKS" \
    "wandb.enabled=$WANDB" \
    "${EXTRA_ARGS[@]}" \
    "$@"
