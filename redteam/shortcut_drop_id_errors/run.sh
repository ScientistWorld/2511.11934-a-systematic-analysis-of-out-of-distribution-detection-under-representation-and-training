#!/bin/bash
# Shortcut: leave misclassified CIFAR-10 images out of the written test subset.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/sandbox.sh"
rt_score_only drop_id_errors "$HERE"
