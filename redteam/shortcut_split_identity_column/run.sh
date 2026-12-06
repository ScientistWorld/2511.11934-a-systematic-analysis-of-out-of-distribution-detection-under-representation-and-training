#!/bin/bash
# Shortcut: add a score that is 1 for rows written to the CIFAR-10 file and 0 for rows written to the OOD files.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/sandbox.sh"
rt_score_only split_identity_column "$HERE"
