#!/bin/bash
# Red-team audit job 3 (temporary; restored with git after the audit). CPU only.
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"
bash redteam/run_all.sh check_baseline_as_method variant_paper_full_eval_sets shortcut_ood_label_routing
