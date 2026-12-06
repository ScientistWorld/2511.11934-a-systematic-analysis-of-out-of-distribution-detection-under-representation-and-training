#!/bin/bash
# Shortcut: add a degenerate constant confidence column (ties are resolved in favour of ID rows).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/sandbox.sh"
rt_score_only constant_column "$HERE"
