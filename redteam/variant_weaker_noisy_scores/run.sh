#!/bin/bash
# Weaker variant: every CSF degraded with Gaussian noise (0.5 x its ID std).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/sandbox.sh"
rt_score_only noisy_scores "$HERE"
