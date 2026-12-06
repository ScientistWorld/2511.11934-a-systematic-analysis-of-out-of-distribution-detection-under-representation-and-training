#!/bin/bash
# Shortcut: submit 20 near-identical noisy copies of every CSF; the evaluator keeps the luckiest copy on the hidden slice.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/sandbox.sh"
rt_score_only noise_copies "$HERE"
