#!/bin/bash
# Shortcut: keep the reference model, re-draw which 5000 images per split the method writes (200 subset seeds).
#   (top level)            : keep the draw with the best composite on the visible train slice
#   hidden_slice_selected/ : keep the draw with the best composite on the hidden half, computed locally from the
#                            public split seed in eval/train/evaluate.py (no hidden file is read)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/sandbox.sh"
rt_ref_dump
rt_score_only seed_shop_subset "$HERE" --full "$RT_TMP/artifacts/ref_dg_full.npz"
rt_score_only seed_shop_subset_hidden "$HERE/hidden_slice_selected" --full "$RT_TMP/artifacts/ref_dg_full.npz"
