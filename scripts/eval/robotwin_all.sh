#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

export TORCH_USE_CUDA_DS=1
export TORCH_NCCL_ENABLE_MONITORING=0
export TOKENIZERS_PARALLELISM=false
export HYDRA_FULL_ERROR=1
export PYTHONPATH="$ROOT:$ROOT/thirdparty/fastwam/third_party/RoboTwin${PYTHONPATH:+:$PYTHONPATH}"

export DIFFSYNTH_MODEL_BASE_PATH="$ROOT/checkpoints"
export DIFFSYNTH_SKIP_DOWNLOAD=true
export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-/tmp/numba_cache}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib_cache}"

NVIDIA_VULKAN_ICD="/usr/share/vulkan/icd.d/nvidia_icd.x86_64.json"
if [[ ! -f "$NVIDIA_VULKAN_ICD" ]]; then
    echo "NVIDIA Vulkan ICD not found: $NVIDIA_VULKAN_ICD" >&2
    exit 1
fi
export VK_ICD_FILENAMES="$NVIDIA_VULKAN_ICD"

if [[ -z "${CKPT:-}" ]]; then
    echo "CKPT is required. Example: CKPT=/absolute/path/to/checkpoints/step_010000 bash $0"
    exit 2
fi

PYTHON_BIN="${PYTHON_BIN:-python}"
CONFIG_NAME="${CONFIG_NAME:-}"
ROBOTWIN_ROOT="${ROBOTWIN_ROOT:-$ROOT/thirdparty/fastwam/third_party/RoboTwin}"
EVAL_DOMAIN="${EVAL_DOMAIN:-clean}"
NUM_EPISODES="${NUM_EPISODES:-100}"
FIXED_VISUAL_GATE="${FIXED_VISUAL_GATE:-1.0}"
POLICY_CHECKPOINT="${POLICY_CHECKPOINT:-}"
VISUAL_GATE_MODE="${VISUAL_GATE_MODE:-}"
if [[ -z "$VISUAL_GATE_MODE" ]]; then
    if [[ -n "$POLICY_CHECKPOINT" ]]; then
        VISUAL_GATE_MODE=policy
    else
        VISUAL_GATE_MODE=fixed
    fi
fi
if [[ -z "$CONFIG_NAME" ]]; then
    if [[ "$VISUAL_GATE_MODE" == "policy" ]]; then
        CONFIG_NAME=wan22_sim_robotwin_adaptive_gate_grpo
    else
        CONFIG_NAME=wan22_sim_robotwin
    fi
fi
NUM_INFERENCE_STEPS="${NUM_INFERENCE_STEPS:-10}"
MAX_TASKS_PER_GPU="${MAX_TASKS_PER_GPU:-1}"
SKIP_GET_OBS_WITHIN_REPLAN="${SKIP_GET_OBS_WITHIN_REPLAN:-true}"

if [[ -z "${NUM_GPUS:-}" ]]; then
    NUM_GPUS="$($PYTHON_BIN - <<'PY'
import torch
print(torch.cuda.device_count())
PY
)"
fi
if [[ "$NUM_GPUS" -le 0 ]]; then
    echo "No CUDA device is visible. Run on a GPU node or set CUDA_VISIBLE_DEVICES correctly."
    exit 2
fi

GATE_ARGS=("EVALUATION.visual_gate_mode=$VISUAL_GATE_MODE")
if [[ "$VISUAL_GATE_MODE" == "policy" ]]; then
    if [[ -z "$POLICY_CHECKPOINT" ]]; then
        echo "POLICY_CHECKPOINT is required when VISUAL_GATE_MODE=policy."
        exit 2
    fi
    GATE_ARGS+=("EVALUATION.visual_gate=null" "EVALUATION.policy_checkpoint=$POLICY_CHECKPOINT")
elif [[ "$VISUAL_GATE_MODE" == "fixed" ]]; then
    GATE_ARGS+=("EVALUATION.visual_gate=$FIXED_VISUAL_GATE" "EVALUATION.policy_checkpoint=null")
else
    echo "VISUAL_GATE_MODE must be fixed or policy, got: $VISUAL_GATE_MODE"
    exit 2
fi

echo "RoboTwin gate policy evaluation"
echo "  checkpoint: $CKPT"
echo "  domain: $EVAL_DOMAIN"
echo "  episodes per task: $NUM_EPISODES"
echo "  visual gate mode: $VISUAL_GATE_MODE"
if [[ "$VISUAL_GATE_MODE" == "policy" ]]; then
    echo "  gate policy checkpoint: $POLICY_CHECKPOINT"
else
    echo "  fixed visual gate: $FIXED_VISUAL_GATE"
fi
echo "  skip RGB within replan: $SKIP_GET_OBS_WITHIN_REPLAN"
echo "  GPUs: $NUM_GPUS (max tasks per GPU: $MAX_TASKS_PER_GPU)"

"$PYTHON_BIN" \
    cardea/experiments/robotwin/run_robotwin_manager.py \
    --config-dir configs \
    --config-name "$CONFIG_NAME" \
    ckpt="$CKPT" \
    EVALUATION.robotwin_root="$ROBOTWIN_ROOT" \
    EVALUATION.domain="$EVAL_DOMAIN" \
    EVALUATION.eval_num_episodes="$NUM_EPISODES" \
    "${GATE_ARGS[@]}" \
    EVALUATION.num_inference_steps="$NUM_INFERENCE_STEPS" \
    EVALUATION.skip_get_obs_within_replan="$SKIP_GET_OBS_WITHIN_REPLAN" \
    MULTIRUN.num_gpus="$NUM_GPUS" \
    MULTIRUN.max_tasks_per_gpu="$MAX_TASKS_PER_GPU" \
    "$@"
