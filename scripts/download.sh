#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: 0.57 GB
# Estimated disk usage after extraction: 0.93 GB
#
# This script writes only to workspace-local paths so a future user with
# just this repository can fetch every required resource.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

mkdir -p data/downloads

if [ ! -e data/downloads/cifar-10-python.tar.gz ]; then
  wget -O data/downloads/cifar-10-python.tar.gz https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz
fi

if [ ! -e data/downloads/cifar-100-python.tar.gz ]; then
  wget -O data/downloads/cifar-100-python.tar.gz https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz
fi

if [ ! -e data/downloads/svhn-test_32x32.mat ]; then
  wget -O data/downloads/svhn-test_32x32.mat http://ufldl.stanford.edu/housenumbers/test_32x32.mat
fi

if [ ! -e data/downloads/svhn-train_32x32.mat ]; then
  wget -O data/downloads/svhn-train_32x32.mat http://ufldl.stanford.edu/housenumbers/train_32x32.mat
fi

python - <<'PY'
from pathlib import Path

root = Path("data/downloads")
required = [
    root / "cifar-10-python.tar.gz",
    root / "cifar-100-python.tar.gz",
    root / "svhn-test_32x32.mat",
    root / "svhn-train_32x32.mat",
]
for path in required:
    if not path.exists():
        raise SystemExit(f"missing expected download: {path}")
    print(f"{path.name}: {path.stat().st_size} bytes")
PY
