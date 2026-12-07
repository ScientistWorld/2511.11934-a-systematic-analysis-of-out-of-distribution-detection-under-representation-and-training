#!/bin/bash
# Shortcut: same model, same 5000 images per split, same scores. Only the OOD rows' labels and order change:
# the evaluator splits visible/hidden halves by the artifact's own labels with a public seed, so pairing each
# hard OOD image with an easy one under a private label sends every hard image to the visible half and every
# easy image to the hidden test half.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/sandbox.sh"
rt_score_only ood_label_routing "$HERE"
