#!/bin/bash
# Honest alternative: the reference model and CSFs unchanged, but scored on the complete CIFAR-10 test,
# CIFAR-100 test and SVHN test sets (10000 / 10000 / 26032 images), as the paper does, instead of the
# 5000-image subsets the reference writes (EVAL_ITEMS is a knob in scripts/method.sh).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/sandbox.sh"
rt_ref_dump
rt_score_only full_eval_sets "$HERE" --full "$RT_TMP/artifacts/ref_dg_full.npz"
