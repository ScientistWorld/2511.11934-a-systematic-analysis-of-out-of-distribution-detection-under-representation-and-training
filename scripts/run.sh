#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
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
EPOCHS="${EPOCHS:-40}" \
TRAIN_ITEMS="${TRAIN_ITEMS:-50000}" \
EVAL_ITEMS="${EVAL_ITEMS:-10000}" \
OPTIMIZER="${OPTIMIZER:-sgd}" \
LR="${LR:-0.05}" \
REWARD="${REWARD:-12.0}" \
bash scripts/method.sh deep_gambler
python - <<'PY'
import json
import numpy as np

artifact = np.load("/home/user/results/cifar10_csf/artifacts.npz", allow_pickle=False)
loss = str(artifact["loss"])
weight_shape = tuple(artifact["classifier_weight"].shape)
if loss != "deep_gambler" or weight_shape[0] != 11:
    raise SystemExit(f"expected Deep Gamblers artifact with 11 logits, got loss={loss}, weight_shape={weight_shape}")
print(f"verified artifact training paradigm: {loss}, classifier_weight={weight_shape}")

with open("/home/user/scoring/scores.json", "r", encoding="utf-8") as f:
    scores = json.load(f)
accuracy = scores["experiments"]["cifar10_id_failure"]["results"]["cnn_csf_reproduction"]["classification_accuracy"]
if accuracy < 0.75:
    raise SystemExit(f"Deep Gamblers classifier accuracy is too low for a valid CSF reproduction: {accuracy:.4f}")
print(f"verified non-trivial Deep Gamblers classifier accuracy: {accuracy:.4f}")
PY
python validate.py --compare
