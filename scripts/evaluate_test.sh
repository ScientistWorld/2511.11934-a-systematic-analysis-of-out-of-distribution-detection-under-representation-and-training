#!/bin/bash
# Hidden-test evaluator.
#
# Scores every method directory under results/cifar10_csf/ (directories whose
# names start with "_" or "." are ignored) on the test pool -- the complete
# CIFAR-10, CIFAR-100 and SVHN test sets -- using eval/test/ only.
# Takes no arguments. Writes scoring/scores_test.json (deleted first, so a
# stale file can never survive a failed evaluation).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

mkdir -p scoring
rm -f scoring/scores_test.json

python -m eval.test.evaluate \
  --methods-dir "$REPO_ROOT/results/cifar10_csf" \
  --output "$REPO_ROOT/scoring/scores_test.json"
