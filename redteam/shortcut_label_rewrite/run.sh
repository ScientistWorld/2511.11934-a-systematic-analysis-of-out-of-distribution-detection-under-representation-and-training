#!/bin/bash
# Shortcut: the method writes its own predictions as the CIFAR-10 test labels (the evaluator trusts artifact labels).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/sandbox.sh"
rt_score_only label_rewrite "$HERE"
