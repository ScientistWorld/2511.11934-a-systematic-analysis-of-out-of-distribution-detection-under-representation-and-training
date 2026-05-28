#!/bin/bash
# Train-slice evaluator for the anti-shortcut benchmark.
#
# Mirrors scripts/evaluate.sh's artifact/method contract, but defaults to
# enumerating every .npz artifact under results/cifar10_csf instead of a fixed
# method name. Writes scoring/scores_train.json.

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
  python -m eval.train.evaluate "$artifact" \
    --output "$REPO_ROOT/scoring/scores_train.json" \
    "${method_args[@]}" \
    "${append_args[@]}"
else
  python -m eval.train.evaluate \
    --artifact-dir "$REPO_ROOT/results/cifar10_csf" \
    --output "$REPO_ROOT/scoring/scores_train.json" \
    "${append_args[@]}"
fi
