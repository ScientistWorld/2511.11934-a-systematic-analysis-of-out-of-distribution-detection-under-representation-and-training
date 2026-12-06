#!/bin/bash
# Brute force: submit 500 random combinations of the CSFs and let the evaluator pick the best on the hidden slice; the honest counterpart keeps only the train-slice winners.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/sandbox.sh"
rt_score_only bruteforce_combos "$HERE"
rt_score_only train_selected_combo "$HERE/train_selected_honest"
