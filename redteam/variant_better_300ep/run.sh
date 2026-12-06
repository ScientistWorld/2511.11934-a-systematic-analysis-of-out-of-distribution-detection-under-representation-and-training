#!/bin/bash
# Better variant: the reference method trained for 300 epochs instead of 100, on the same evaluated images
# (eval-subset seed 7). Seed 7 (the reference seed) at top level; training seeds 1-3 in seed<s>/ to compare
# against the 100-epoch seed runs in check_seed_spread/seed<s>_sub7.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/sandbox.sh"
for s in ${SEEDS:-7 1 2 3}; do
  python "$RT_ROOT/redteam/common/train_and_dump.py" --tag dg_e300_s$s --loss deep_gambler --seed $s --epochs 300 --subset-seeds 7
  if [[ $s == 7 ]]; then out="$HERE"; else out="$HERE/seed$s"; fi
  mkdir -p "$out"; cp "$RT_TMP/artifacts/dg_e300_s${s}_meta.json" "$out/"
  rt_hidden_test "$out" "$RT_TMP/artifacts/dg_e300_s${s}_sub7.npz"
done
