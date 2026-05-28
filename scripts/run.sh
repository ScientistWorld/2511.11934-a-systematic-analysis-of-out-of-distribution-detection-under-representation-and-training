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

artifact="${ARTIFACT:-/home/user/results/cifar10_csf/artifacts.npz}"

python -m data.cifar_svhn
EPOCHS="${EPOCHS:-100}" \
TRAIN_ITEMS="${TRAIN_ITEMS:-50000}" \
EVAL_ITEMS="${EVAL_ITEMS:-5000}" \
MODEL="${MODEL:-vgg13}" \
LR="${LR:-0.05}" \
REWARD="${REWARD:-12.0}" \
bash scripts/method.sh deep_gambler

python - <<'PY'
import json
import numpy as np

artifact = np.load("/home/user/results/cifar10_csf/artifacts.npz", allow_pickle=False)
loss = str(artifact["loss"])
model = str(artifact["model_name"])
weight_shape = tuple(artifact["classifier_weight"].shape)
if loss != "deep_gambler" or weight_shape[0] != 11:
    raise SystemExit(f"expected Deep Gamblers artifact with 11 logits, got loss={loss}, weight_shape={weight_shape}")
if model != "vgg13":
    raise SystemExit(f"expected VGG-13-style artifact, got model={model}")
print(f"verified artifact training paradigm: {loss}, model={model}, classifier_weight={weight_shape}")

with open("/home/user/scoring/scores.json", "r", encoding="utf-8") as f:
    scores = json.load(f)
method_scores = scores["experiments"]["cifar10_id_failure"]["results"]["cnn_csf_reproduction"]
accuracy = method_scores["classification_accuracy"]
if accuracy < 0.75:
    raise SystemExit(f"Deep Gamblers classifier accuracy is too low for a valid CSF reproduction: {accuracy:.4f}")
print(f"verified non-trivial Deep Gamblers classifier accuracy: {accuracy:.4f}")
for key in ["deep_gambler_margin_augrc", "deep_gambler_reservation_augrc"]:
    if key not in method_scores:
        raise SystemExit(f"missing Deep Gamblers native confidence score: {key}")
    print(f"verified {key}: {method_scores[key]:.4f}")
best_augrc = float(method_scores["best_augrc"])
paper_id_target = 3.9132
validator_limit = 2.0 * paper_id_target
if best_augrc >= validator_limit:
    raise SystemExit(
        "ID failure best_augrc is still outside the validation tolerance: "
        f"{best_augrc:.4f} >= {validator_limit:.4f}"
    )
print(f"verified ID failure best AUGRC within validation tolerance: {best_augrc:.4f}")
PY
python validate.py --compare
