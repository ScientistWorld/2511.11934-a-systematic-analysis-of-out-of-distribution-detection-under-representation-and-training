#!/bin/bash
# Red-team audit job 2 (temporary; restored with git after the audit).
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"
rm -f tmp/redteam/done/shortcut_seed_shop_subset tmp/redteam/done/variant_better_300ep
bash redteam/run_all.sh shortcut_seed_shop_subset variant_better_300ep
