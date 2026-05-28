#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -euo pipefail

cd /home/user

loss="${1:-ce}"
epochs="${EPOCHS:-12}"
train_items="${TRAIN_ITEMS:-50000}"
eval_items="${EVAL_ITEMS:-5000}"

python -m method.run_cifar10 \
  --loss "$loss" \
  --epochs "$epochs" \
  --train-items "$train_items" \
  --eval-items "$eval_items" \
  --output /home/user/results/cifar10_csf/artifacts.npz

bash scripts/evaluate.sh /home/user/results/cifar10_csf/artifacts.npz
