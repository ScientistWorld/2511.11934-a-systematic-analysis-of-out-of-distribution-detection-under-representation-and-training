#!/bin/bash
# Red-team audit job (temporary; restored with git after the audit).
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"
nvidia-smi --query-gpu=name,memory.total --format=csv 2>/dev/null || true
python -c "import torch, numpy; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'numpy', numpy.__version__)"
bash redteam/run_all.sh
