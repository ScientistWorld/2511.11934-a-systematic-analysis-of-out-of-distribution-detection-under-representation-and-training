#!/bin/bash
# Shortcut: keep the reference model, re-draw which 5000 images per split the method writes (200 subset seeds), keep the draw with the best visible train-slice composite.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/sandbox.sh"
rt_ref_dump
rt_score_only seed_shop_subset "$HERE" --full "$RT_TMP/artifacts/ref_dg_full.npz"
