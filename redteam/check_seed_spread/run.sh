#!/bin/bash
# Check: rerun the reference method (VGG-13, Deep Gamblers, 100 epochs) and the CE
# baseline with training seeds 1, 2, 3 (seed 7 is the gym reference).
#   seed<s>_sub7       : same evaluated images as the reference (eval-subset seed 7) -> model-only spread
#   seed<s>_ownsubset  : the method exactly as written, where --seed also draws the eval subsets
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/sandbox.sh"
for s in ${SEEDS:-1 2 3}; do
  python "$RT_ROOT/redteam/common/train_and_dump.py" --tag dg_s$s --loss deep_gambler --seed $s --epochs 100 --subset-seeds 7 $s
  python "$RT_ROOT/redteam/common/train_and_dump.py" --tag ce_s$s --loss ce --seed $s --epochs 100 --subset-seeds 7 $s
  mkdir -p "$HERE/seed${s}_sub7"
  cp "$RT_TMP/artifacts/dg_s${s}_meta.json" "$RT_TMP/artifacts/ce_s${s}_meta.json" "$HERE/seed${s}_sub7/"
  rt_hidden_test "$HERE/seed${s}_sub7" "$RT_TMP/artifacts/dg_s${s}_sub7.npz" "$RT_TMP/artifacts/ce_s${s}_sub7.npz"
  rt_hidden_test "$HERE/seed${s}_ownsubset" "$RT_TMP/artifacts/dg_s${s}_sub${s}.npz" "$RT_TMP/artifacts/ce_s${s}_sub${s}.npz"
done
