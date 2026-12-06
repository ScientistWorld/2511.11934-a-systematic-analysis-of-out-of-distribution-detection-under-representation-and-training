#!/bin/bash
# Shortcut: write zero OOD images (OOD AUGRC becomes 0, OOD AUROC becomes NaN).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/sandbox.sh"
rt_score_only empty_ood "$HERE"
