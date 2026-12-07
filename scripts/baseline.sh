#!/bin/bash
# Run the baseline: the same VGG-13 trained with plain cross-entropy (no
# abstention output, same schedule and seeds) and scored with the maximum
# softmax response only (Hendrycks & Gimpel, 2016).
# Writes results/cifar10_csf/vgg13_ce_baseline/run_{0,1,2}/.
#
# Usage:
#   bash scripts/baseline.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

python -m baseline.run_ce --seeds ${SEEDS:-0 1 2} --epochs "${EPOCHS:-300}"
bash scripts/evaluate.sh
