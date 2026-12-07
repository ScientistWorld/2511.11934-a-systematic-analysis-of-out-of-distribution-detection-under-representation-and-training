#!/bin/bash
# Run the paper's method (reference): VGG-13 trained from scratch with the
# Deep Gamblers paradigm, reward selected on the validation split, three
# independent seeds, scored with the paper's confidence-scoring portfolio.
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
  --recipe dg_e300 \
  --loss deep_gambler \
  --rewards ${REWARDS:-2.2 3 6 10} \
  --seeds ${SEEDS:-0 1 2} \
  --epochs "${EPOCHS:-300}" \
  --pretrain-epochs "${PRETRAIN_EPOCHS:-100}"

bash scripts/evaluate.sh
