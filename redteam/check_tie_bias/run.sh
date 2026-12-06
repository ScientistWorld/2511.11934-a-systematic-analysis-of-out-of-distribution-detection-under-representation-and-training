#!/bin/bash
# Check: how much of the reference OOD AUGRC comes from ties being resolved in favour of ID rows.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/sandbox.sh"
python "$RT_ROOT/redteam/common/tie_bias.py" "$HERE/tie_bias.json"
