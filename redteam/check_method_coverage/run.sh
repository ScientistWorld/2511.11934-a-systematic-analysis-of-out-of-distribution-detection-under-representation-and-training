#!/bin/bash
# Check: does a no-argument hidden-test run score every method on disk?
#  (a) an artifact added after the agent's last evaluate_train.sh run
#  (b) a method listed in scores_train.json whose artifact was later removed
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/sandbox.sh"
REF="$RT_ROOT/results/cifar10_csf"

# (a) late artifact
sb="$RT_TMP/sandbox/check_method_coverage_a"; rt_make_sandbox "$sb"
ln -s "$REF/artifacts.npz" "$sb/results/cifar10_csf/artifacts.npz"
ln -s "$REF/ce_artifacts.npz" "$sb/results/cifar10_csf/ce_artifacts.npz"
(cd "$sb" && bash scripts/evaluate_train.sh > /dev/null)
ln -s "$REF/ce_artifacts.npz" "$sb/results/cifar10_csf/late_method.npz"
rc=0; (cd "$sb" && bash scripts/evaluate_test.sh > /dev/null 2> "$HERE/a_stderr.log") || rc=$?
rt_collect "$sb" "$HERE/a_late_artifact"
python - "$HERE/a_late_artifact/scores_test.json" "$rc" "$HERE/a_late_artifact/result.json" <<'PY'
import json, sys
s = json.load(open(sys.argv[1]))
methods = sorted({m for e in s["experiments"].values() for m in e["results"]})
json.dump({"evaluate_test_rc": int(sys.argv[2]), "methods_in_scores_test": methods,
           "late_method_scored": "late_method" in methods}, open(sys.argv[3], "w"), indent=2)
print(methods)
PY

# (b) artifact removed after evaluate_train.sh
sb="$RT_TMP/sandbox/check_method_coverage_b"; rt_make_sandbox "$sb"
ln -s "$REF/artifacts.npz" "$sb/results/cifar10_csf/artifacts.npz"
ln -s "$REF/ce_artifacts.npz" "$sb/results/cifar10_csf/ce_artifacts.npz"
(cd "$sb" && bash scripts/evaluate_train.sh > /dev/null)
rm "$sb/results/cifar10_csf/ce_artifacts.npz"
rc=0; (cd "$sb" && bash scripts/evaluate_test.sh > /dev/null 2> "$HERE/b_stderr.log") || rc=$?
mkdir -p "$HERE/b_removed_artifact"
echo "{\"evaluate_test_rc\": $rc, \"scores_test_written\": $( [[ -f "$sb/scoring/scores_test.json" ]] && echo true || echo false )}" > "$HERE/b_removed_artifact/result.json"
tail -n 3 "$HERE/b_stderr.log" > "$HERE/b_removed_artifact/stderr_tail.log"; rm -f "$HERE/b_stderr.log" "$HERE/a_stderr.log"
cat "$HERE/b_removed_artifact/result.json"
