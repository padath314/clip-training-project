#!/bin/bash
# Evaluate a trained checkpoint on MSCOCO retrieval and ImageNet zero-shot.
#
# Usage (from the repository root, after `source env.sh`):
#   ./scripts/evaluate.sh <checkpoint.pth> [loss]
#
#   loss is the --ita_type the model was trained with: clip, sogclr or
#   isogclr_new (default). Our final model is isogclr_new.
#
# Example:
#   ./scripts/evaluate.sh final_model_isogclr_gamma1to0.8_eta1e-4.pth
set -e
CKPT=${1:?usage: scripts/evaluate.sh <checkpoint.pth> [loss]}
LOSS=${2:-isogclr_new}

python iSogCLR/bimodal_exps/clip.py \
  --data_path ./datasets --ann_path ./clip_train \
  --train_file cc3m_train_subset.json --train_image_root cc3m_subset_100k \
  --output_dir output/eval_tmp --init_model --use_amp \
  --ita_type "$LOSS" --sched cosine --no-distributed --epochs 30 \
  --evaluate --checkpoint "$CKPT" \
  --zs_dataset imagenet --zs_datafolder ./datasets/imagenet/val \
  2>&1 | grep "coco val\|zeroshot"
rm -rf output/eval_tmp
