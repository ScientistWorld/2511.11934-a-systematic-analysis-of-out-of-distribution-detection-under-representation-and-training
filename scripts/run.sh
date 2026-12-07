#!/bin/bash
# Job script submitted via action.yaml.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

# Refresh the default full-slice scores from existing method artifacts after
# evaluator changes. This CPU job does not retrain the classifier.
bash scripts/evaluate.sh results/cifar10_csf/artifacts.npz cnn_csf_reproduction
APPEND=1 bash scripts/evaluate.sh results/cifar10_csf/ce_artifacts.npz vgg13_ce_baseline

bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh

python validate.py --compare

python - <<'PY'
import json

ref = json.load(open("scoring/reference.json"))["experiments"]
scores = json.load(open("scoring/scores.json"))["experiments"]
for exp_name, exp_ref in ref.items():
    method_scores = scores.get(exp_name, {}).get("results", {}).get("cnn_csf_reproduction", {})
    missing = sorted(metric for metric in exp_ref["metrics"] if metric not in method_scores)
    if missing:
        raise SystemExit(f"cnn_csf_reproduction missing metrics for {exp_name}: {missing}")
print("score schema check passed")
PY
