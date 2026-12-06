#!/bin/bash
# Check: a failed run whose confidence scores are all NaN - does it get its worst value everywhere?
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/sandbox.sh"
rt_score_only all_nan "$HERE"
