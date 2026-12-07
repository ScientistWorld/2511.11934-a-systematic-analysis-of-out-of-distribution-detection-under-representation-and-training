#!/bin/bash
# Reproduce the reference end to end: paper method, baseline, then the public
# and hidden-test evaluations.
#
# Assumes data is downloaded (scripts/download.sh) and runs inside the
# container with a GPU (about 7 VGG-13 trainings of 300 epochs each).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

bash scripts/method.sh
bash scripts/baseline.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
