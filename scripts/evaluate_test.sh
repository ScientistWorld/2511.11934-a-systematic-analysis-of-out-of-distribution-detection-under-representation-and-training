#!/bin/bash
# Held-out test-slice evaluator for the anti-shortcut benchmark.
#
# Mirrors scripts/evaluate.sh's artifact/method contract. With no positional
# artifact, it reads scoring/scores_train.json and scores the same method keys
# on the eval/test code path. Writes scoring/scores_test.json.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

mkdir -p scoring

artifact="${1:-}"
method_name="${2:-}"
append_args=()
if [[ "${APPEND:-0}" == "1" ]]; then
  append_args=(--append)
fi

if [[ -n "$artifact" ]]; then
  method_args=()
  if [[ -n "$method_name" ]]; then
    method_args=(--method-name "$method_name")
  fi
  python -m eval.test.evaluate "$artifact" \
    --output "$REPO_ROOT/scoring/scores_test.json" \
    "${method_args[@]}" \
    "${append_args[@]}"
else
  python -m eval.test.evaluate \
    --artifact-dir "$REPO_ROOT/results/cifar10_csf" \
    --train-scores "$REPO_ROOT/scoring/scores_train.json" \
    --train-details "$REPO_ROOT/results/cifar10_csf/eval_train_details.json" \
    --output "$REPO_ROOT/scoring/scores_test.json" \
    "${append_args[@]}"
fi
