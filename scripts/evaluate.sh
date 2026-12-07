#!/bin/bash
# Standard public evaluation (self-contained: uses eval/ and data/ only).
#
# Every method is a directory results/cifar10_csf/<method_name>/ holding one
# run_<i>/ directory per independent training run (at least 3). Each run
# directory contains train_pool.npz (public pool) and test_pool.npz (hidden
# test pool) with:
#   class_scores      float (N, 10)  CIFAR-10 class scores; prediction = argmax
#   confidence        float (N, K)   K <= 128 confidence scores, higher = trust more
#   confidence_names  str   (K,)
#   pool_digest       str            data.pools.load_pool(<pool>).digest
# Rows follow data.pools.load_pool(<pool>).images order.
#
# This script scores every method on the public train pool and writes
# scoring/scores.json (same numbers as scripts/evaluate_train.sh).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

mkdir -p scoring
python -m eval.train.evaluate \
  --methods-dir "$REPO_ROOT/results/cifar10_csf" \
  --output "$REPO_ROOT/scoring/scores.json"
