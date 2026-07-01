#!/usr/bin/env bash
# Open-loop CSV export for FastWAM checkpoints (all episodes by default).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
AHAWAM_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

export REPO_PATH="${REPO_PATH:-/mnt/r/share/zwy/Project/RLinf}"
export AHAWAM_ROOT="${AHAWAM_ROOT}"
export AHAWAM_PATH="${AHAWAM_ROOT}/src"
export DIFFSYNTH_MODEL_BASE_PATH="${DIFFSYNTH_MODEL_BASE_PATH:-${AHAWAM_ROOT}/checkpoints}"
export DIFFSYNTH_SKIP_DOWNLOAD="${DIFFSYNTH_SKIP_DOWNLOAD:-true}"
export PYTHONPATH="${REPO_PATH}:${AHAWAM_PATH}:${PYTHONPATH:-}"

AHAWAM_CONDA_ENV="${AHAWAM_CONDA_ENV:-/mnt/r/share/zwy/Project/RLinf/.venv}"
export PATH="${AHAWAM_CONDA_ENV}/bin:${PATH}"

R1PRO_DATA="${R1PRO_DATA:-/mnt/r/DATA/FW/r1_pro_data_convert_chassis}"
AHAWAM_TEXT_EMBED_CACHE="${AHAWAM_TEXT_EMBED_CACHE:-/mnt/r/share/zwy/Project/AHA-WAM/data/text_embeds_cache/r1_pro_chassis}"

CHECKPOINT="${CHECKPOINT:-/mnt/r/share/zwy/Project/AHA-WAM/user_checkpoints/12-62-fastwam/checkpoints/weights/step_002500.pt}"
DATASET_STATS="${DATASET_STATS:-/mnt/r/share/zwy/Project/AHA-WAM/user_checkpoints/12-62-fastwam/dataset_stats.json}"
STEPS="${STEPS:-1000000}"
ACTION_HORIZON="${ACTION_HORIZON:-16}"
SAVE_CSV="${SAVE_CSV:-${AHAWAM_ROOT}/results/12-62-fastwam_openloop_csv}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

# Optional: set EPISODE_INDEX for a single episode, or EPISODE_START + EPISODE_END for a range.
EPISODE_INDEX="${EPISODE_INDEX:-}"
EPISODE_START="${EPISODE_START:-}"
EPISODE_END="${EPISODE_END:-}"

cd "${AHAWAM_ROOT}"
mkdir -p "${SAVE_CSV}"

EXTRA_ARGS=()
if [[ -n "${EPISODE_INDEX}" ]]; then
  EXTRA_ARGS+=(--episode-index "${EPISODE_INDEX}")
fi
if [[ -n "${EPISODE_START}" && -n "${EPISODE_END}" ]]; then
  EXTRA_ARGS+=(--episode-start "${EPISODE_START}" --episode-end "${EPISODE_END}")
fi

echo "[eval-csv] python=$(which python)"
echo "[eval-csv] checkpoint=${CHECKPOINT}"
echo "[eval-csv] dataset_stats=${DATASET_STATS}"
echo "[eval-csv] test_data=${R1PRO_DATA}"
echo "[eval-csv] save_csv=${SAVE_CSV}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" python bt/fastwam_eval_policy_csv.py \
    --checkpoint "${CHECKPOINT}" \
    --dataset-stats "${DATASET_STATS}" \
    --task r1_pro_chassis_fastwam \
    --test-data "${R1PRO_DATA}" \
    --config-override "data.train.text_embedding_cache_dir=${AHAWAM_TEXT_EMBED_CACHE}" \
    --config-override "model.action_dit_pretrained_path=${DIFFSYNTH_MODEL_BASE_PATH}/ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt" \
    --steps "${STEPS}" \
    --action-horizon "${ACTION_HORIZON}" \
    --save-csv "${SAVE_CSV}" \
    "${EXTRA_ARGS[@]}"
