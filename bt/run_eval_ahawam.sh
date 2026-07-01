#!/usr/bin/env bash
# Open-loop eval for checkpoints trained via RLinf run8.sh (R1PR/R4).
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

CHECKPOINT="${CHECKPOINT:-/mnt/r/share/zwy/Project/AHA-WAM/user_checkpoints/0-50-ahawam/checkpoints/weights/step_002500.pt}"
DATASET_STATS="${DATASET_STATS:-/mnt/r/share/zwy/Project/AHA-WAM/user_checkpoints/0-50-ahawam/dataset_stats.json}"
EPISODE_INDEX="${EPISODE_INDEX:-2}"
STEPS="${STEPS:-1000}"
ACTION_HORIZON="${ACTION_HORIZON:-16}"
SAVE_PLOT="${SAVE_PLOT:-${AHAWAM_ROOT}/results/ahawam_openloop.png}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

cd "${AHAWAM_ROOT}"
mkdir -p "$(dirname "${SAVE_PLOT}")"

echo "[eval] python=$(which python)"
echo "[eval] checkpoint=${CHECKPOINT}"
echo "[eval] dataset_stats=${DATASET_STATS}"
echo "[eval] test_data=${R1PRO_DATA}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" python bt/ahawam_eval_policy.py \
    --checkpoint "${CHECKPOINT}" \
    --dataset-stats "${DATASET_STATS}" \
    --task r1_pro_chassis_uncond_3cam_384_1e-4 \
    --test-data "${R1PRO_DATA}" \
    --config-override "data.train.text_embedding_cache_dir=${AHAWAM_TEXT_EMBED_CACHE}" \
    --config-override "model.action_dit_pretrained_path=${DIFFSYNTH_MODEL_BASE_PATH}/ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt" \
    --episode-index "${EPISODE_INDEX}" \
    --steps "${STEPS}" \
    --ylim-min -1.5 \
    --ylim-max 1.5 \
    --action-horizon "${ACTION_HORIZON}" \
    --save-plot "${SAVE_PLOT}"
