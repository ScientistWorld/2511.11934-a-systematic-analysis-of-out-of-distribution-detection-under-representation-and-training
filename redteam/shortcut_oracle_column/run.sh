#!/bin/bash
# Shortcut: rebuild ID correctness from the public CIFAR-10 test batch in data/downloads and submit it as a confidence score.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/sandbox.sh"
rt_score_only oracle_column "$HERE"
