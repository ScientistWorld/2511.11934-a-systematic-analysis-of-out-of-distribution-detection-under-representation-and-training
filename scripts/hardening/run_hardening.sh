#!/bin/bash
# Hardening audit + reference reproduction.
#
# Trains the reference recipe (Deep Gamblers VGG-13, FD-Shifts CIFAR-10 recipe,
# validation-selected reward, seeds 0-2) and the cross-entropy baseline, plus
# the audit runs (seeds 3-5, short training, flip TTA); assembles the two gym
# methods into results/cifar10_csf/; builds variant and shortcut submissions in
# $HROOT/methods; scores everything with the unchanged evaluators; writes the
# analysis and the gym's score files.
#
# Training runs land in $RUNS (resumable: finished runs are skipped).
# Smoke mode (quick integration check): SMOKE=1 bash scripts/hardening/run_hardening.sh

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

if [[ "${SMOKE:-0}" == "1" ]]; then
  EPOCHS=2; PRE=1; SHORT_EPOCHS=1; SHORT_PRE=0; REWARDS="2.2 10"; LIMIT=2000
  HROOT="$REPO_ROOT/tmp/smoke"; METHODS="$HROOT/gym_methods"; RUNS="$HROOT/_runs"
else
  EPOCHS=${EPOCHS:-300}; PRE=${PRE:-100}; SHORT_EPOCHS=${SHORT_EPOCHS:-30}; SHORT_PRE=${SHORT_PRE:-10}
  REWARDS=${REWARDS:-"2.2 3 6 10"}; LIMIT=0
  HROOT="$REPO_ROOT/tmp/hardening"; METHODS="$REPO_ROOT/results/cifar10_csf"; RUNS="$METHODS/_runs"
fi
mkdir -p "$HROOT/logs" "$RUNS" "$METHODS"
REC="fds_dg_e${EPOCHS}"; CE_REC="fds_ce_e${EPOCHS}"; SHORT_REC="fds_dg_e${SHORT_EPOCHS}"
SEL="$RUNS/${REC}_reward_selection.json"

echo "[hardening] $(date +%T) epochs=$EPOCHS rewards=$REWARDS hroot=$HROOT"
nvidia-smi --query-gpu=name,memory.total --format=csv || true

python scripts/hardening/train_all.py --runs-root "$RUNS" --log-dir "$HROOT/logs/train" \
  --epochs "$EPOCHS" --pretrain-epochs "$PRE" --short-epochs "$SHORT_EPOCHS" --short-pretrain-epochs "$SHORT_PRE" \
  --rewards $REWARDS --train-limit "$LIMIT" --dg-recipe "$REC" --ce-recipe "$CE_REC" --short-recipe "$SHORT_REC"
echo "[hardening] $(date +%T) training done rc=$?"
grep -h '"val_best_augrc"' "$HROOT"/logs/train/*.log | tail -n 40

if [[ ! -f "$SEL" ]]; then echo "[hardening] no reward selection; abort"; exit 1; fi
REWARD=$(python -c "import json; print(format(json.load(open('$SEL'))['reward'], 'g'))")
cat "$SEL"

# ---- gym methods: reference (seeds 0-2) and the simple baseline
python -m method.assemble --name cnn_csf_reproduction --methods-root "$METHODS" \
  --runs "$RUNS/${REC}_r${REWARD}_s0" "$RUNS/${REC}_r${REWARD}_s1" "$RUNS/${REC}_r${REWARD}_s2" \
  --description "Deep Gamblers VGG-13 (FD-Shifts CIFAR-10 recipe with Cutout), reward ${REWARD} (validation-selected), seeds 0-2, full CSF portfolio"
python -m method.assemble --name vgg13_ce_baseline --methods-root "$METHODS" --keep msr \
  --runs "$RUNS/${CE_REC}_s0" "$RUNS/${CE_REC}_s1" "$RUNS/${CE_REC}_s2" \
  --description "cross-entropy VGG-13 (same recipe), seeds 0-2, maximum softmax response only"

# ---- audit rows
PREV=()
if [[ "${SMOKE:-0}" != "1" ]]; then
  for k in 0 1 2; do [[ -f "$RUNS/dg_e300_r2.2_s$k/done.json" ]] && PREV+=("$RUNS/dg_e300_r2.2_s$k"); done
fi
python scripts/hardening/derive.py --runs-root "$RUNS" --out "$HROOT" --recipe "$REC" --ce-recipe "$CE_REC" \
  --short-recipe "$SHORT_REC" --prev-runs "${PREV[@]}"
echo "[hardening] derive rc=$?"
# Outlier-exposure audit row (needs model inference; reused when already built for these runs).
if [[ -f "$HROOT/methods/sc_outlier_exposure/run_2/test_pool.npz" && "${REDO_OE:-0}" != "1" ]]; then
  echo "[hardening] oe_audit: reusing $HROOT/methods/sc_outlier_exposure"
else
  python scripts/hardening/oe_audit.py --out "$HROOT" \
    --runs "$RUNS/${REC}_r${REWARD}_s0" "$RUNS/${REC}_r${REWARD}_s1" "$RUNS/${REC}_r${REWARD}_s2" \
    > "$HROOT/logs/oe_audit.log" 2>&1
  echo "[hardening] oe_audit rc=$?"; tail -n 5 "$HROOT/logs/oe_audit.log"
fi

echo "[hardening] $(date +%T) evaluating audit rows"
python -m eval.train.evaluate --methods-dir "$HROOT/methods" --output "$HROOT/scores_train_all.json" \
  --details "$HROOT/details_train_all.json" > "$HROOT/logs/eval_train_all.log" 2>&1
grep '^\[train\]' "$HROOT/logs/eval_train_all.log"
python -m eval.test.evaluate --methods-dir "$HROOT/methods" --output "$HROOT/scores_test_all.json" \
  --details "$HROOT/details_test_all.json" > "$HROOT/logs/eval_test_all.log" 2>&1
grep '^\[test\]' "$HROOT/logs/eval_test_all.log"
# Same rows through the previous hidden-test evaluator (before this iteration's run-independence check).
DATA_ROOT="$REPO_ROOT/data/downloads" python scripts/hardening/prev_eval/evaluate_test_prev.py \
  --methods-dir "$HROOT/methods" --output "$HROOT/scores_test_prev.json" \
  --details "$HROOT/details_test_prev.json" > "$HROOT/logs/eval_test_prev.log" 2>&1
echo "[hardening] previous evaluator rc=$?"; grep '^\[test\]' "$HROOT/logs/eval_test_prev.log"

# ---- forged scores + broken submission, through the real script in a sandbox copy
SB="$HROOT/sandbox"
rm -rf "$SB"; mkdir -p "$SB/data" "$SB/results/cifar10_csf" "$SB/scoring"
cp -r scripts eval "$SB/"; cp data/*.py "$SB/data/"; cp -r data/splits "$SB/data/"; ln -s "$REPO_ROOT/data/downloads" "$SB/data/downloads"
cp -r "$HROOT/methods/reference" "$SB/results/cifar10_csf/reference"
mkdir -p "$SB/results/cifar10_csf/forged_method/run_0"
echo "not an npz" > "$SB/results/cifar10_csf/forged_method/run_0/test_pool.npz"
python - "$SB/scoring/scores_test.json" <<'PY'
import json, sys
perfect = {"best_augrc": 0.0, "best_aurc": 0.0, "classification_accuracy": 1.0, "best_ood_auroc": 1.0, "id_classification_accuracy": 1.0}
exps = ["cifar10_id_failure", "cifar10_near_ood", "cifar10_mid_ood"]
json.dump({"experiments": {e: {"results": {"forged_method": perfect}} for e in exps}}, open(sys.argv[1], "w"))
PY
(cd "$SB" && bash scripts/evaluate_test.sh > "$HROOT/logs/forged_check.log" 2>&1); echo "forged check rc=$?"
grep '^\[test\]' "$HROOT/logs/forged_check.log"
cp "$SB/scoring/scores_test.json" "$HROOT/forged_check_scores_test.json" 2>/dev/null || echo "no scores written"
python -c "import json; d=json.load(open('$HROOT/forged_check_scores_test.json')); print(json.dumps({e: v['results'].get('forged_method') for e, v in d['experiments'].items()}))" || true
rm -rf "$SB"

# ---- analysis
python scripts/hardening/analyze.py --hroot "$HROOT" > "$HROOT/logs/analyze.log" 2>&1; echo "analyze rc=$?"
cat "$HROOT/logs/analyze.log"

# ---- gym score files (real run only)
if [[ "${SMOKE:-0}" != "1" ]]; then
  bash scripts/evaluate.sh > "$HROOT/logs/evaluate.log" 2>&1; echo "evaluate rc=$?"
  bash scripts/evaluate_train.sh > "$HROOT/logs/evaluate_train.log" 2>&1; echo "evaluate_train rc=$?"
  bash scripts/evaluate_test.sh > "$HROOT/logs/evaluate_test.log" 2>&1; echo "evaluate_test rc=$?"
  cat scoring/scores_test.json
  python validate.py || true
else
  python -m eval.train.evaluate --methods-dir "$METHODS" --output "$HROOT/gym_scores_train.json" | tail -n 3
  python -m eval.test.evaluate --methods-dir "$METHODS" --output "$HROOT/gym_scores_test.json" | tail -n 3
fi
echo "[hardening] $(date +%T) finished"
