#!/bin/bash
# Run a baseline method from the paper.
#
# Baselines are simple reference methods the paper compares against. 
# Implement this only if applicable, i.e. the paper has baselines.
# You do not need to implement all baselines to begin — 
# just enough to validate that the evaluation pipeline works 
# and provide a reference point. You can decide to expand more baselines later.
# Each baseline must be actually run and scored through evaluate.sh
# so the numbers are verified, not self-reported.
# You can decide what this baseline script should do yourself.
#
# Usage:
#   bash scripts/baseline.sh [ce]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

baseline="${1:-ce}"
case "$baseline" in
  ce)
    output="${OUTPUT:-$REPO_ROOT/results/cifar10_csf/ce_artifacts.npz}"
    method_name="${METHOD_NAME:-vgg13_ce_baseline}"
    python -m baseline.run_ce \
      --epochs "${EPOCHS:-100}" \
      --optimizer "${OPTIMIZER:-sgd}" \
      --lr "${LR:-0.05}" \
      --reward "${REWARD:-12.0}" \
      --model "${MODEL:-vgg13}" \
      --train-items "${TRAIN_ITEMS:-50000}" \
      --eval-items "${EVAL_ITEMS:-5000}" \
      --output "$output"
    APPEND="${APPEND:-1}" bash scripts/evaluate.sh "$output" "$method_name"
    ;;
  *)
    echo "Unknown baseline: $baseline" >&2
    exit 2
    ;;
esac
