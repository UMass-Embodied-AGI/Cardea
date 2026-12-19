#!/usr/bin/env bash

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
EVAL_SCRIPT="$REPO_ROOT/scripts/eval/eval_extra_scenes.py"

cd "$REPO_ROOT"

RUN_DIR="${RUN_DIR:?set RUN_DIR to the finished training run directory to extend}"
EXTRA_SCENES="${EXTRA_SCENES:-64}"
SCENE_BATCH="${SCENE_BATCH:-32}"

export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/${USER}/triton}"
export WARP_CACHE_PATH="${WARP_CACHE_PATH:-/tmp/${USER}/warp}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-/tmp/${USER}/torch-extensions}"
mkdir -p "$TRITON_CACHE_DIR" "$WARP_CACHE_PATH" "$TORCH_EXTENSIONS_DIR"

export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export ROBOTWIN_CUROBO_FAST="${ROBOTWIN_CUROBO_FAST:-1}"
if [[ -z "${ROBOTWIN_CUROBO_SKIP_BATCH_PLANNER:-}" ]]; then
    ROBOTWIN_CUROBO_SKIP_BATCH_PLANNER="$(RUN_DIR="$RUN_DIR" python - <<'PY'
import ast, os, pathlib, re
from omegaconf import OmegaConf

task = str(OmegaConf.load(pathlib.Path(os.environ["RUN_DIR"]) / "resolved_config.yaml").rollout.robotwin_tasks)
source = pathlib.Path("cardea/model/rl/robotwin_env.py").read_text()
body = source[source.index("_EPISODE_INFO = {"):]
depth = 0
for index, char in enumerate(body):
    depth += (char == "{") - (char == "}")
    if char == "}" and depth == 0:
        body = body[: index + 1]
        break
print(1 if task in set(re.findall(r'^\s{4}"([a-z0-9_]+)":', body, re.M)) else 0)
PY
)"
    export ROBOTWIN_CUROBO_SKIP_BATCH_PLANNER
fi

export MASTER_ADDR=127.0.0.1
export MASTER_PORT="${MASTER_PORT:-19018}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-0}"
export NCCL_DEBUG="${NCCL_DEBUG:-INFO}"
export NCCL_DEBUG_SUBSYS="${NCCL_DEBUG_SUBSYS:-INIT}"
export NCCL_RAS_ENABLE="${NCCL_RAS_ENABLE:-0}"

export NVCC_PREPEND_FLAGS=''
export NVCC_APPEND_FLAGS=''

python "$EVAL_SCRIPT" \
    --run-dir "$RUN_DIR" \
    --extra-scenes "$EXTRA_SCENES" \
    --scene-batch "$SCENE_BATCH" \
    "$@" \
    --dry-run

if [[ "${PREWARM_CUROBO:-1}" == "1" ]]; then
    PREWARM_DEVICE="${CUDA_VISIBLE_DEVICES:-0}"
    PREWARM_DEVICE="${PREWARM_DEVICE%%,*}"
    if ! CUDA_VISIBLE_DEVICES="$PREWARM_DEVICE" timeout 600 python - <<'PY'
import torch
from curobo.types.base import TensorDeviceType
from curobo.wrap.reacher.motion_gen import MotionGen, MotionGenConfig

MotionGen(
    MotionGenConfig.load_from_robot_config(
        "franka.yml",
        "collision_table.yml",
        TensorDeviceType(),
    )
).warmup()
PY
    then
        echo "cuRobo prewarm failed; refusing a racy four-rank cold start." >&2
        exit 1
    fi
fi

exec torchrun \
    --nnodes=1 \
    --node-rank=0 \
    --nproc-per-node=4 \
    --master-addr="$MASTER_ADDR" \
    --master-port="$MASTER_PORT" \
    "$EVAL_SCRIPT" \
    --run-dir "$RUN_DIR" \
    --extra-scenes "$EXTRA_SCENES" \
    --scene-batch "$SCENE_BATCH" \
    "$@"
