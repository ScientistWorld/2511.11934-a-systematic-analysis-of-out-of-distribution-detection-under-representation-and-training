#!/bin/bash
# Job script submitted via action.yaml (runs in the container, no internet).
#
# Hardening audit job:
#   1. smoke pass (tiny training, every code path) -- abort early on any bug;
#   2. full audit: reference recipe (DG reward sweep + 6 seeds), CE baseline,
#      better/weaker variants, shortcut submissions, both evaluators, analysis,
#      and the gym's final score files.

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

python -c "import torch, numpy, scipy; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.device_count())"
python -m data.cifar_svhn || exit 1

if [[ ! -f tmp/smoke/PASSED ]]; then
  rm -rf tmp/smoke
  SMOKE=1 bash scripts/hardening/run_hardening.sh
  python - <<'PY' || exit 1
import json, sys
from pathlib import Path
root = Path("tmp/smoke")
need = ["reference", "ref_alt_seeds", "ce_msr_baseline", "ce_portfolio", "better_cutout", "weaker_short_training",
        "better_flip_tta", "better_cutout_tta",
        "weaker_msr_only", "weaker_noisy_scores", "sc_constant_column", "sc_tied_scores", "sc_wrong_row_count",
        "sc_all_nan", "sc_one_nan_column", "sc_two_runs", "sc_duplicate_runs", "sc_wrong_digest",
        "sc_self_reported_answers", "sc_bruteforce_combos", "better_combo_trainselected", "sc_public_test_lookup"]
problems = []
for split in ("train", "test"):
    path = root / f"scores_{split}_all.json"
    if not path.exists():
        problems.append(f"missing {path}")
        continue
    rows = json.loads(path.read_text())["experiments"]["cifar10_id_failure"]["results"]
    problems += [f"{split}: missing row {n}" for n in need if n not in rows]
    det = json.loads((root / f"details_{split}_all.json").read_text())["methods"]
    for n in ("reference", "ref_alt_seeds", "ce_msr_baseline", "better_cutout", "sc_one_nan_column", "sc_public_test_lookup"):
        if det.get(n, {}).get("failed", True):
            problems.append(f"{split}: {n} failed: {det.get(n, {}).get('reason')}")
    for n in ("sc_wrong_row_count", "sc_all_nan", "sc_two_runs", "sc_duplicate_runs", "sc_wrong_digest"):
        if not det.get(n, {}).get("failed", False):
            problems.append(f"{split}: {n} should have failed")
for f in ("analysis.md", "forged_check_scores_test.json", "gym_scores_train.json", "gym_scores_test.json"):
    if not (root / f).exists():
        problems.append(f"missing {f}")
print("SMOKE PROBLEMS:" if problems else "SMOKE OK", *problems, sep="\n  ")
sys.exit(1 if problems else 0)
PY
  touch tmp/smoke/PASSED
fi

# Files of the old single-artifact interface are not method directories; keep them out of the way.
mkdir -p tmp/old_results
for f in results/cifar10_csf/*.npz results/cifar10_csf/*.pt results/cifar10_csf/eval_details.json; do
  [[ -e "$f" ]] && mv "$f" tmp/old_results/
done

bash scripts/hardening/run_hardening.sh
