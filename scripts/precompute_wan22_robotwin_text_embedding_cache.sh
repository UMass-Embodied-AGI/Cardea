#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

if [[ -n "${PYTHONPATH:-}" ]]; then
  export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH}"
else
  export PYTHONPATH="${REPO_ROOT}"
fi
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export HYDRA_FULL_ERROR="${HYDRA_FULL_ERROR:-1}"

NUM_PROCESSES="${NUM_PROCESSES:-1}"
MAIN_PROCESS_PORT="${MAIN_PROCESS_PORT:-29524}"
ACCELERATE_CONFIG_FILE="${ACCELERATE_CONFIG_FILE:-configs/accelerate/gpu1.yaml}"
CONFIG_NAME="wan22_robotwin_joint_3cam384_1e-4.yaml"
SCRIPT_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --num_processes|--num-processes|-n)
      if [[ $# -lt 2 ]]; then
        echo "error: $1 requires a value" >&2
        exit 2
      fi
      NUM_PROCESSES="$2"
      shift 2
      ;;
    --num_processes=*|--num-processes=*)
      NUM_PROCESSES="${1#*=}"
      shift
      ;;
    *)
      SCRIPT_ARGS+=("$1")
      shift
      ;;
  esac
done

echo "Precomputing RoboTwin clean Wan2.2 text embeddings"
echo "config=${CONFIG_NAME} processes=${NUM_PROCESSES} accelerate_config=${ACCELERATE_CONFIG_FILE}"

accelerate launch \
  --config_file "${ACCELERATE_CONFIG_FILE}" \
  --num_processes "${NUM_PROCESSES}" \
  --main_process_port "${MAIN_PROCESS_PORT}" \
  cardea/tools/preprocess_wan22_text_embeddings.py \
  --config-dir=. \
  --config-name="${CONFIG_NAME}" \
  "${SCRIPT_ARGS[@]}"
