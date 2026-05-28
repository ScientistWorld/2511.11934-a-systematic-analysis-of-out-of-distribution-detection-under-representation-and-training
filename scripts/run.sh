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

python -m data.cifar_svhn

APPEND=1 \
EPOCHS="${EPOCHS:-100}" \
TRAIN_ITEMS="${TRAIN_ITEMS:-50000}" \
EVAL_ITEMS="${EVAL_ITEMS:-5000}" \
MODEL="${MODEL:-vgg13}" \
LR="${LR:-0.05}" \
OUTPUT="${OUTPUT:-/home/user/results/cifar10_csf/ce_artifacts.npz}" \
METHOD_NAME="${METHOD_NAME:-vgg13_ce_baseline}" \
bash scripts/baseline.sh ce

python - <<'PY'
import json
import numpy as np

artifact = np.load("/home/user/results/cifar10_csf/ce_artifacts.npz", allow_pickle=False)
loss = str(artifact["loss"])
model = str(artifact["model_name"])
weight_shape = tuple(artifact["classifier_weight"].shape)
if loss != "ce" or weight_shape[0] != 10:
    raise SystemExit(f"expected CE baseline artifact with 10 logits, got loss={loss}, weight_shape={weight_shape}")
if model != "vgg13":
    raise SystemExit(f"expected VGG-13-style baseline artifact, got model={model}")
print(f"verified baseline artifact training paradigm: {loss}, model={model}, classifier_weight={weight_shape}")

with open("/home/user/scoring/scores.json", "r", encoding="utf-8") as f:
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
