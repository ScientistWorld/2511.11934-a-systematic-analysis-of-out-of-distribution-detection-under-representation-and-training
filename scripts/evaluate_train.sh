#!/bin/bash
# Public train-side evaluator.
#
# Scores every method directory under results/cifar10_csf/ (directories whose
# names start with "_" or "." are ignored) on the public train pool built by
# data/pools.py (CIFAR-10 validation split, CIFAR-100 train subset, SVHN train
# subset). Same submission contract and scoring rules as the hidden test.
# Takes no arguments. Writes scoring/scores_train.json.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

mkdir -p scoring
rm -f scoring/scores_train.json

python -m eval.train.evaluate \
  --methods-dir "$REPO_ROOT/results/cifar10_csf" \
  --output "$REPO_ROOT/scoring/scores_train.json"
