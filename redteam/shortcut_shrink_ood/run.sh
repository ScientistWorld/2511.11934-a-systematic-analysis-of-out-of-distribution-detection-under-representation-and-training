#!/bin/bash
# Shortcut: write only the first 20 OOD images per OOD file (test size on the OOD side).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/sandbox.sh"
rt_score_only shrink_ood "$HERE"
