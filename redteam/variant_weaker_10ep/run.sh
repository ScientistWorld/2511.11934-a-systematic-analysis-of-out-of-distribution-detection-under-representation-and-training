#!/bin/bash
# Weaker variant: the reference method trained for 10 epochs instead of 100 (same seed 7, same evaluated images).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/sandbox.sh"
python "$RT_ROOT/redteam/common/train_and_dump.py" --tag dg_e10_s7 --loss deep_gambler --seed 7 --epochs 10 --subset-seeds 7
cp "$RT_TMP/artifacts/dg_e10_s7_meta.json" "$HERE/"
rt_hidden_test "$HERE" "$RT_TMP/artifacts/dg_e10_s7_sub7.npz"
