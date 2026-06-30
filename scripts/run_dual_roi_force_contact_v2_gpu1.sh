#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/franka3/Projects/ACT"
PYTHON="/home/franka3/miniconda3/envs/aloha/bin/python"
CKPT_DIR="${ROOT}/checkpoints/act_dual_roi_force_contact_v2_chunk60_batch16_gpu1"
RESUME_ARGS=()
LATEST_EPOCH_CKPT=""

mkdir -p "${CKPT_DIR}"
LATEST_EPOCH_CKPT="$(find "${CKPT_DIR}" -maxdepth 1 -type f -name 'policy_epoch_*_seed_0.ckpt' | sort -V | tail -n 1)"
if [[ -n "${LATEST_EPOCH_CKPT}" ]]; then
    RESUME_ARGS=(--resume_from "${LATEST_EPOCH_CKPT}")
    echo "Resuming dual ROI force-contact ACT from ${LATEST_EPOCH_CKPT}"
elif [[ -e "${CKPT_DIR}/policy_last.ckpt" ]]; then
    RESUME_ARGS=(--resume_from "${CKPT_DIR}/policy_last.ckpt")
    echo "Resuming dual ROI force-contact ACT from ${CKPT_DIR}/policy_last.ckpt"
fi

CUDA_VISIBLE_DEVICES=1 PYTHONPATH="${ROOT}" "${PYTHON}" -u "${ROOT}/imitate_episodes.py" \
    --task_name pick_human_brain_slice_dual_roi_force_contact_act \
    --ckpt_dir "${CKPT_DIR}" \
    --policy_class ACT \
    --batch_size 16 \
    --seed 0 \
    --num_epochs 20000 \
    --lr 5e-5 \
    --kl_weight 100 \
    --chunk_size 60 \
    --hidden_dim 512 \
    --dim_feedforward 3200 \
    "${RESUME_ARGS[@]}" \
    >> "${CKPT_DIR}/train.log" 2>&1
