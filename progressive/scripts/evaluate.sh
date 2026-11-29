#!/usr/bin/env bash
set -e

cd "$(dirname "${BASH_SOURCE[0]}")/.."
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate fsfm


for dataset in celeba64_std_100c cdfv2_8 vgg2_100p_256; do
    CUDA_VISIBLE_DEVICES=2 python tools/evaluate_retrieval.py \
        --checkpoints "/mnt/data/fuanlan/project/ibot_progressive/outputs/ms1mv3_stage2/2026-11-17_15-23-34/online_best.pth" \
        --configs "configs/eval/$dataset.yaml" \
        --num_workers 8 \
        --batch_size 1280 \
        --output "/mnt/data/fuanlan/project/ibot_progressive/outputs/evaluation/$dataset.json"
done
