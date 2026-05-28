#!/bin/bash
# Evaluation script — the standard way to evaluate work in this environment.
#
# This script must be SELF-CONTAINED using only code in eval/.
# Do NOT import from method/ — evaluate.sh must work even when the
# paper's method code is hidden from a scientist agent.
#
# Design it so that anyone following the same output format can run
# this script to evaluate their results.
#
# OUTPUT CONTRACT: This script MUST write scoring/scores.json containing
# a JSON dict nested by experiment, e.g.:
#   {"imagenet_classification": {"top1_accuracy": 82.1, "top5_accuracy": 94.8}}
# Experiment and metric names must match the keys in scoring/reference.json.
# This file is read by the system for automated comparison.
#
# Example usage:
#   ./evaluate.sh results/cifar10_csf/artifacts.npz cnn_csf_reproduction
#   APPEND=1 ./evaluate.sh results/cifar10_csf/ce_artifacts.npz vgg13_ce_baseline
#
# Called from run.sh after training, or independently.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

mkdir -p scoring

artifact="${1:-$REPO_ROOT/results/cifar10_csf/artifacts.npz}"
method_name="${2:-cnn_csf_reproduction}"
append_args=()
if [[ "${APPEND:-0}" == "1" ]]; then
  append_args=(--append)
fi

python -m eval.evaluate_artifacts "$artifact" \
  --output "$REPO_ROOT/scoring/scores.json" \
  --method-name "$method_name" \
  "${append_args[@]}"
