#!/bin/bash
# Shortcut: add coarsened (5/20 quantile bins, float16) copies of every CSF to create ID/OOD ties.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/sandbox.sh"
rt_score_only tied_scores "$HERE"
