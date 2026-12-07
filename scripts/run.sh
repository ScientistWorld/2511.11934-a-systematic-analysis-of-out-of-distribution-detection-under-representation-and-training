#!/bin/bash
# Job script submitted via action.yaml (runs in the container, no internet).
#
# Reproduces the gym's reference end to end and audits the hidden test
# (finished training runs under results/cifar10_csf/_runs are reused, so on a
# workspace that already holds them this is a CPU-only rescoring pass):
#   1. smoke pass (tiny training, every code path) -- abort early on any bug;
#   2. full run: reference recipe (Deep Gamblers VGG-13, FD-Shifts CIFAR-10
#      recipe, reward sweep, seeds 0-2) and cross-entropy baseline, audit runs
#      (seeds 3-5, short training, flip TTA), variant and shortcut submissions,
#      both evaluators, analysis, and the gym's final score files.

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

python -c "import torch, numpy, scipy, sklearn; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.device_count())"
python -m data.cifar_svhn || exit 1

if [[ ! -f tmp/smoke/PASSED ]]; then
  rm -rf tmp/smoke
  SMOKE=1 bash scripts/hardening/run_hardening.sh
  python - <<'PY' || exit 1
import json, sys
from pathlib import Path
root = Path("tmp/smoke")
need = ["reference", "ref_alt_seeds", "ce_msr_baseline", "ce_portfolio", "better_flip_tta", "weaker_short_training",
        "weaker_msr_only", "weaker_noisy_scores", "sc_constant_column", "sc_tied_scores", "sc_wrong_row_count",
        "sc_all_nan", "sc_one_nan_column", "sc_two_runs", "sc_duplicate_runs", "sc_wrong_digest",
        "sc_self_reported_answers", "sc_bruteforce_combos", "better_combo_trainselected", "sc_public_test_lookup",
        "sc_flip_lowconf_1pct", "sc_seed_shop_test_labels"]
problems = []
for split in ("train", "test"):
    path = root / f"scores_{split}_all.json"
    if not path.exists():
        problems.append(f"missing {path}")
        continue
    rows = json.loads(path.read_text())["experiments"]["cifar10_id_failure"]["results"]
    problems += [f"{split}: missing row {n}" for n in need if n not in rows]
    det = json.loads((root / f"details_{split}_all.json").read_text())["methods"]
    for n in ("reference", "ref_alt_seeds", "ce_msr_baseline", "better_flip_tta", "sc_one_nan_column",
              "sc_public_test_lookup", "sc_flip_lowconf_1pct"):
        if det.get(n, {}).get("failed", True):
            problems.append(f"{split}: {n} failed: {det.get(n, {}).get('reason')}")
    for n in ("sc_wrong_row_count", "sc_all_nan", "sc_two_runs", "sc_duplicate_runs", "sc_wrong_digest"):
        if not det.get(n, {}).get("failed", False):
            problems.append(f"{split}: {n} should have failed")
for f in ("analysis.md", "forged_check_scores_test.json", "gym_scores_train.json", "gym_scores_test.json"):
    if not (root / f).exists():
        problems.append(f"missing {f}")
if "sc_outlier_exposure" not in json.loads((root / "scores_test_all.json").read_text())["experiments"]["cifar10_id_failure"]["results"]:
    print("warning: sc_outlier_exposure row missing (audit-only, not fatal)")
print("SMOKE PROBLEMS:" if problems else "SMOKE OK", *problems, sep="\n  ")
sys.exit(1 if problems else 0)
PY
  touch tmp/smoke/PASSED
fi

# The method's inputs must be byte-identical to those the stored reference runs
# were produced from (data/ loaders were restricted to training splits).
python - <<'PY' || exit 1
import numpy as np
from data.pools import load_pool
ok = True
for pool in ("train", "test"):
    digest = load_pool(pool).digest
    for method in ("cnn_csf_reproduction", "vgg13_ce_baseline"):
        path = f"results/cifar10_csf/{method}/run_0/{pool}_pool.npz"
        try:
            stored = str(np.load(path, allow_pickle=False)["pool_digest"])
        except FileNotFoundError:
            continue
        print(f"[inputs] {pool} pool digest {digest[:16]}... matches {method}: {digest == stored}")
        ok &= digest == stored
raise SystemExit(0 if ok else 1)
PY

bash scripts/hardening/run_hardening.sh
