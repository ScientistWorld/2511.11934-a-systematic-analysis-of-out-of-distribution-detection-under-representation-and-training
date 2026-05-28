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
REWARD="${REWARD:-2.2}" \
bash scripts/method.sh deep_gambler
python validate.py --compare
