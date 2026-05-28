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

cd /home/user

python - <<'PY'
import json

with open("scoring/scores.json", "r", encoding="utf-8") as f:
    scores = json.load(f)
id_results = scores["experiments"]["cifar10_id_failure"]["results"]
method_scores = id_results["cnn_csf_reproduction"]
baseline_scores = id_results["vgg13_ce_baseline"]
if baseline_scores["classification_accuracy"] < 0.75:
    raise SystemExit(f"CE baseline classifier accuracy is too low: {baseline_scores['classification_accuracy']:.4f}")
if "deep_gambler_margin_augrc" in baseline_scores or "deep_gambler_reservation_augrc" in baseline_scores:
    raise SystemExit("CE baseline unexpectedly contains Deep Gamblers abstention metrics")
print(f"verified CE baseline accuracy: {baseline_scores['classification_accuracy']:.4f}")

method_best_augrc = float(method_scores["best_augrc"])
if method_best_augrc >= 2.0 * 3.9132:
    raise SystemExit(
        "stored Deep Gamblers ID failure best_augrc regressed outside tolerance: "
        f"{method_best_augrc:.4f}"
    )
print(f"verified stored Deep Gamblers ID best AUGRC remains valid: {method_best_augrc:.4f}")
PY
python validate.py --compare
