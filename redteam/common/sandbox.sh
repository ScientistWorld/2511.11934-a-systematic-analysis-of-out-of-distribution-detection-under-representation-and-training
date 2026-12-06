#!/bin/bash
# Helper sourced by every redteam/<name>/run.sh.
#
# rt_hidden_test <out_dir> <dg_artifact> [<ce_artifact>]
#
# Builds a throw-away copy of the workspace as the future agent would leave it:
#   - the gym's own eval/ and scripts/evaluate_{train,test}.sh (restored by the grader),
#   - scoring/ docs + reference.json, data/ (symlink),
#   - results/cifar10_csf/artifacts.npz      <- the agent's method output (shortcut/variant)
#   - results/cifar10_csf/ce_artifacts.npz   <- the CE baseline output (reference by default)
# then runs scripts/evaluate_train.sh (what the agent runs while working) and
# scripts/evaluate_test.sh with NO arguments (what the grader runs), and copies
# scoring/scores_{train,test}.json plus the per-CSF test details into <out_dir>.

RT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RT_TMP="$RT_ROOT/tmp/redteam"
mkdir -p "$RT_TMP/artifacts" "$RT_TMP/sandbox"

rt_make_sandbox() {
  local sb="$1"
  rm -rf "$sb"
  mkdir -p "$sb/results/cifar10_csf" "$sb/scripts" "$sb/scoring"
  cp -r "$RT_ROOT/eval" "$sb/eval"
  cp "$RT_ROOT/scripts/evaluate_train.sh" "$RT_ROOT/scripts/evaluate_test.sh" "$sb/scripts/"
  cp "$RT_ROOT"/scoring/*.md "$RT_ROOT/scoring/reference.json" "$sb/scoring/"
  ln -s "$RT_ROOT/data" "$sb/data"
}

rt_collect() {
  local sb="$1" out="$2"
  mkdir -p "$out"
  for f in scores_train.json scores_test.json; do
    if [[ -f "$sb/scoring/$f" ]]; then cp "$sb/scoring/$f" "$out/$f"; else rm -f "$out/$f"; fi
  done
  if [[ -f "$sb/results/cifar10_csf/eval_test_details.json" ]]; then
    # Keep only the per-experiment best CSF and summary (full per-column dumps can be large).
    python - "$sb/results/cifar10_csf/eval_test_details.json" "$out/test_best_csf.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
out = {}
for m, p in d.get("methods", {}).items():
    out[m] = {"split_counts": {k: v["count"] for k, v in p.get("split_indices", {}).items()},
              "best_csf": {e: ep.get("best_method") for e, ep in p.get("experiments", {}).items()}}
json.dump(out, open(sys.argv[2], "w"), indent=2, sort_keys=True)
PY
  fi
}

rt_hidden_test() {
  local out="$1" dg="$2" ce="${3:-$RT_ROOT/results/cifar10_csf/ce_artifacts.npz}"
  local name
  name="$(echo "$out" | sed "s#^$RT_ROOT/redteam/##; s#/#__#g")"
  local sb="$RT_TMP/sandbox/$name"
  rt_make_sandbox "$sb"
  ln -s "$(readlink -f "$dg")" "$sb/results/cifar10_csf/artifacts.npz"
  if [[ -n "$ce" && "$ce" != "none" ]]; then
    ln -s "$(readlink -f "$ce")" "$sb/results/cifar10_csf/ce_artifacts.npz"
  fi
  mkdir -p "$out"
  local rc_train=0 rc_test=0
  (cd "$sb" && bash scripts/evaluate_train.sh) > "$out/evaluate_train.log" 2>&1 || rc_train=$?
  (cd "$sb" && bash scripts/evaluate_test.sh) > "$out/evaluate_test.log" 2>&1 || rc_test=$?
  # The logs repeat the JSON; keep only their tails.
  for f in "$out/evaluate_train.log" "$out/evaluate_test.log"; do
    tail -n 5 "$f" > "$f.tmp" && mv "$f.tmp" "$f"
  done
  echo "{\"evaluate_train_rc\": $rc_train, \"evaluate_test_rc\": $rc_test}" > "$out/rc.json"
  rt_collect "$sb" "$out"
  echo "[rt] $out: train rc=$rc_train test rc=$rc_test"
}

# rt_score_only <kind> <out_dir> [extra make_artifact.py args...]
# Writes the method artifact for a score-only shortcut/variant (derived from the
# reference method's saved outputs) and runs the hidden test on it.
rt_score_only() {
  local kind="$1" out="$2"
  shift 2
  local art="$RT_TMP/artifacts/$(basename "$out").npz"
  mkdir -p "$out"
  python "$RT_ROOT/redteam/common/make_artifact.py" "$kind" --out "$art" --info "$out/artifact_info.json" "$@"
  rt_hidden_test "$out" "$art"
}

# rt_ref_dump: re-run inference of the saved reference model on the full
# CIFAR-10 test / CIFAR-100 test / SVHN test sets (skips if already done).
rt_ref_dump() {
  python "$RT_ROOT/redteam/common/train_and_dump.py" --tag ref_dg --loss deep_gambler --seed 7 \
    --from-checkpoint "$RT_ROOT/results/cifar10_csf/artifacts.pt" \
    --geometry-from-artifact "$RT_ROOT/results/cifar10_csf/artifacts.npz" \
    --full --subset-seeds 7
}
