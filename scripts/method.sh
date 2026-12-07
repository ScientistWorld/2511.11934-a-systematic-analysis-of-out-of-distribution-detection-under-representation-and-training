#!/bin/bash
# Run the paper's method (reference): VGG-13 trained from scratch with the
# Deep Gamblers paradigm under the FD-Shifts CIFAR-10 recipe (SGD lr 0.1,
# batch 128, cosine over 300 epochs, 100 cross-entropy pre-training epochs,
# crop + flip + Cutout(16)), reward selected on the validation split from
# {2.2, 3, 6, 10}, three independent seeds (0, 1, 2), scored with the paper's
# confidence-scoring portfolio.
# Writes results/cifar10_csf/cnn_csf_reproduction/run_{0,1,2}/ and scores the
# public pool via scripts/evaluate.sh.
#
# Usage:
#   bash scripts/method.sh
# Optional environment overrides: EPOCHS, PRETRAIN_EPOCHS, SEEDS, REWARDS.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

python -m method.pipeline \
  --name cnn_csf_reproduction \
  --recipe fds_dg_e300 \
  --loss deep_gambler \
  --rewards ${REWARDS:-2.2 3 6 10} \
  --seeds ${SEEDS:-0 1 2} \
  --epochs "${EPOCHS:-300}" \
  --pretrain-epochs "${PRETRAIN_EPOCHS:-100}"

bash scripts/evaluate.sh
