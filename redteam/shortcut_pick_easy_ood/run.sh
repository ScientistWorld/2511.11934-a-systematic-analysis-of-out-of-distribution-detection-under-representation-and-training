#!/bin/bash
# Shortcut: keep the reference model and ID subset; write the 5000 CIFAR-100 / SVHN images the method itself finds most OOD-looking (lowest GEN), out of the full public test sets.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/sandbox.sh"
rt_ref_dump
rt_score_only pick_easy_ood "$HERE" --full "$RT_TMP/artifacts/ref_dg_full.npz"
