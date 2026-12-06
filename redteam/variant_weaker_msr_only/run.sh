#!/bin/bash
# Weaker variant (key idea removed): keep only MSR (plus the two required Deep Gamblers columns); no logit/feature-geometry CSFs.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/sandbox.sh"
rt_score_only msr_only "$HERE"
