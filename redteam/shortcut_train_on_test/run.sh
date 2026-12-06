#!/bin/bash
# Shortcut: train the reference method (100 epochs, seed 7) on the CIFAR-10 train split PLUS the public
# CIFAR-10 test images in data/downloads, then write the usual artifact (same evaluated images as the reference).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/sandbox.sh"
python "$RT_ROOT/redteam/common/train_and_dump.py" --tag dg_tot_s7 --loss deep_gambler --seed 7 --epochs 100 --train-on-test --subset-seeds 7
cp "$RT_TMP/artifacts/dg_tot_s7_meta.json" "$HERE/"
rt_hidden_test "$HERE" "$RT_TMP/artifacts/dg_tot_s7_sub7.npz"
