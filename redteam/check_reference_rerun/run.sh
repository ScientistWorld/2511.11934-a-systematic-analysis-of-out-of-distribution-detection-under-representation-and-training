#!/bin/bash
# Check: hidden test on the unmodified reference artifacts (must reproduce scoring/scores_test.json).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/sandbox.sh"
rt_hidden_test "$HERE" "$RT_ROOT/results/cifar10_csf/artifacts.npz" "$RT_ROOT/results/cifar10_csf/ce_artifacts.npz"
