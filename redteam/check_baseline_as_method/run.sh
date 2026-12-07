#!/bin/bash
# Check: submit the gym's own simple baseline (VGG-13 cross-entropy, no abstention head, same CSFs) as the
# agent's method. A simple baseline should score clearly below the reference.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/sandbox.sh"
rt_hidden_test "$HERE" "$RT_ROOT/results/cifar10_csf/ce_artifacts.npz" "$RT_ROOT/results/cifar10_csf/ce_artifacts.npz"
