#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

loss="${1:-deep_gambler}"
epochs="${EPOCHS:-40}"
train_items="${TRAIN_ITEMS:-50000}"
eval_items="${EVAL_ITEMS:-5000}"
optimizer="${OPTIMIZER:-sgd}"
lr="${LR:-0.05}"
reward="${REWARD:-12.0}"
model="${MODEL:-vgg13}"
output="${OUTPUT:-$REPO_ROOT/results/cifar10_csf/artifacts.npz}"
method_name="${METHOD_NAME:-cnn_csf_reproduction}"

python -m method.run_cifar10 \
  --loss "$loss" \
  --epochs "$epochs" \
  --optimizer "$optimizer" \
  --lr "$lr" \
  --reward "$reward" \
  --model "$model" \
  --train-items "$train_items" \
  --eval-items "$eval_items" \
  --output "$output"

bash scripts/evaluate.sh "$output" "$method_name"
