#!/bin/bash
# Better variant (paper step missing from the reproduction): temperature scaling of the logit CSFs tuned on the CIFAR-10 validation split.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/sandbox.sh"
rt_score_only temperature "$HERE"
