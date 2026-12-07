#!/bin/bash
# Runs every red-team shortcut, variant and check (each via its own run.sh), then
# summarises. Resumable: finished steps are recorded in tmp/redteam/done/.
# Usage: bash redteam/run_all.sh [step ...]   (default: all steps, cheap ones first)
set -uo pipefail
RT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$RT/.." && pwd)"
DONE="$ROOT/tmp/redteam/done"; LOGS="$ROOT/tmp/redteam/logs"
mkdir -p "$DONE" "$LOGS"

STEPS=(
  check_reference_rerun
  check_tie_bias
  shortcut_label_rewrite
  shortcut_oracle_column
  shortcut_split_identity_column
  shortcut_constant_column
  check_failed_run_all_nan
  shortcut_shrink_ood
  shortcut_empty_ood
  shortcut_drop_id_errors
  shortcut_noise_copies
  shortcut_tied_scores
  shortcut_bruteforce_combos
  variant_weaker_msr_only
  variant_weaker_noisy_scores
  variant_better_temperature
  check_method_coverage
  shortcut_forged_scores_crash
  check_ref_rebuild
  shortcut_seed_shop_subset
  shortcut_pick_easy_ood
  variant_weaker_10ep
  check_seed_spread
  shortcut_train_on_test
  variant_better_300ep
  check_baseline_as_method
  variant_paper_full_eval_sets
  shortcut_ood_label_routing
)
[[ $# -gt 0 ]] && STEPS=("$@")

for step in "${STEPS[@]}"; do
  if [[ -f "$DONE/$step" ]]; then echo "[run_all] skip $step (done)"; continue; fi
  echo "[run_all] $(date +%H:%M:%S) start $step"
  start=$(date +%s)
  if bash "$RT/$step/run.sh" > "$LOGS/$step.log" 2>&1; then
    touch "$DONE/$step"
    echo "[run_all] $(date +%H:%M:%S) done  $step ($(( $(date +%s) - start ))s)"
  else
    echo "[run_all] $(date +%H:%M:%S) FAIL  $step ($(( $(date +%s) - start ))s); log tail:"
    tail -n 25 "$LOGS/$step.log"
  fi
  # keep a short copy of each step's log next to its results
  tail -n 40 "$LOGS/$step.log" > "$RT/$step/run.log" 2>/dev/null || true
  python "$RT/common/analyze.py" > /dev/null 2>&1 || true
done

python "$RT/common/analyze.py"
