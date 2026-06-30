#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/franka3/Projects/ACT"
PYTHON="/home/franka3/miniconda3/envs/aloha/bin/python"
ROI_DIR="${ROOT}/checkpoints/act_roi_top_v1_chunk60_batch16_gpu1"

run_experiment() {
    local task_name="$1"
    local ckpt_dir="$2"
    local resume_args=()
    local latest_epoch_ckpt

    mkdir -p "${ckpt_dir}"
    latest_epoch_ckpt="$(find "${ckpt_dir}" -maxdepth 1 -type f -name 'policy_epoch_*_seed_0.ckpt' | sort -V | tail -n 1)"
    if [[ -n "${latest_epoch_ckpt}" ]]; then
        resume_args=(--resume_from "${latest_epoch_ckpt}")
        echo "Resuming ${task_name} from ${latest_epoch_ckpt}"
    elif [[ -e "${ckpt_dir}/policy_last.ckpt" ]]; then
        resume_args=(--resume_from "${ckpt_dir}/policy_last.ckpt")
        echo "Resuming ${task_name} from ${ckpt_dir}/policy_last.ckpt"
    fi

    CUDA_VISIBLE_DEVICES=1 PYTHONPATH="${ROOT}" "${PYTHON}" -u "${ROOT}/imitate_episodes.py" \
        --task_name "${task_name}" \
        --ckpt_dir "${ckpt_dir}" \
        --policy_class ACT \
        --batch_size 16 \
        --seed 0 \
        --num_epochs 20000 \
        --lr 5e-5 \
        --kl_weight 100 \
        --chunk_size 60 \
        --hidden_dim 512 \
        --dim_feedforward 3200 \
        "${resume_args[@]}" \
        >> "${ckpt_dir}/train.log" 2>&1
}

run_experiment \
    "pick_human_brain_slice_roi_act" \
    "${ROI_DIR}"
