#!/bin/bash
# Hardening audit: train the reference recipe and its variants, build shortcut
# submissions, and score everything with the unchanged evaluators.
#
# Training runs land in $RUNS (resumable: finished runs are skipped). Gym
# methods (reference + baseline) are assembled into $METHODS; audit rows go to
# $HROOT/methods and are scored into $HROOT/scores_{train,test}_all.json.
#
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
rm -f "$HROOT/sweep.finished" "$HROOT/stream_a.finished"
REC="dg_e${EPOCHS}"; CE_REC="ce_e${EPOCHS}"; CUT_REC="dg_e${EPOCHS}_cut16"; SHORT_REC="dg_e${SHORT_EPOCHS}"
SEL="$RUNS/${REC}_reward_selection.json"

NGPU=$(python -c "import torch; print(torch.cuda.device_count())")
DEV_A="cuda:0"
if [[ "$NGPU" -gt 1 ]]; then DEV_B="cuda:1"; else DEV_B="cuda:0"; fi
echo "[hardening] $(date +%T) gpus=$NGPU epochs=$EPOCHS rewards=$REWARDS hroot=$HROOT"
nvidia-smi --query-gpu=name,memory.total --format=csv || true

common=(--runs-root "$RUNS" --methods-root "$METHODS" --train-limit "$LIMIT" --no-assemble)

stream_a() {
  python -m method.pipeline --name cnn_csf_reproduction --recipe "$REC" --loss deep_gambler --rewards $REWARDS \
    --seeds 0 1 2 --epochs "$EPOCHS" --pretrain-epochs "$PRE" --device "$DEV_A" "${common[@]}"
  touch "$HROOT/sweep.finished"
  python -m method.pipeline --name _alt --recipe "$REC" --loss deep_gambler --reward-from "$SEL" \
    --seeds 3 4 --epochs "$EPOCHS" --pretrain-epochs "$PRE" --device "$DEV_A" "${common[@]}"
  touch "$HROOT/stream_a.finished"
}

stream_b() {
  python -m method.pipeline --name _ce --recipe "$CE_REC" --loss ce --seeds 0 1 2 --epochs "$EPOCHS" \
    --device "$DEV_B" "${common[@]}"
  while [[ ! -f "$SEL" && ! -f "$HROOT/sweep.finished" ]]; do sleep 30; done
  if [[ ! -f "$SEL" ]]; then echo "no reward selection; skipping dependent runs"; return 1; fi
  python -m method.pipeline --name _cut --recipe "$CUT_REC" --loss deep_gambler --reward-from "$SEL" --cutout 16 \
    --seeds 0 1 2 --epochs "$EPOCHS" --pretrain-epochs "$PRE" --device "$DEV_B" "${common[@]}"
  python -m method.pipeline --name _short --recipe "$SHORT_REC" --loss deep_gambler --reward-from "$SEL" \
    --seeds 0 1 2 --epochs "$SHORT_EPOCHS" --pretrain-epochs "$SHORT_PRE" --device "$DEV_B" "${common[@]}"
  python -m method.pipeline --name _alt --recipe "$REC" --loss deep_gambler --reward-from "$SEL" \
    --seeds 5 --epochs "$EPOCHS" --pretrain-epochs "$PRE" --device "$DEV_B" "${common[@]}"
  # Flip test-time augmentation recomputed from saved checkpoints (no retraining).
  local r
  r=$(python -c "import json; print(format(json.load(open('$SEL'))['reward'], 'g'))")
  for k in 0 1 2; do
    while [[ ! -f "$RUNS/${REC}_r${r}_s${k}/done.json" && ! -f "$HROOT/stream_a.finished" ]]; do sleep 30; done
    for rec in "$REC" "$CUT_REC"; do
      if [[ -f "$RUNS/${rec}_r${r}_s${k}/model.pt" ]]; then
        python -m method.run_cifar10 --run-dir "$RUNS/${rec}_r${r}_s${k}_tta" --init-from "$RUNS/${rec}_r${r}_s${k}/model.pt" \
          --tta-flip 1 --loss deep_gambler --reward "$r" --seed "$k" --device "$DEV_B" --train-limit "$LIMIT"
      fi
    done
  done
}

stream_a > "$HROOT/logs/stream_a.log" 2>&1 &
PID_A=$!
stream_b > "$HROOT/logs/stream_b.log" 2>&1 &
PID_B=$!
wait $PID_A; RC_A=$?
wait $PID_B; RC_B=$?
echo "[hardening] $(date +%T) training streams done rc_a=$RC_A rc_b=$RC_B"
tail -n 5 "$HROOT/logs/stream_a.log" "$HROOT/logs/stream_b.log"
grep -h '"reward_selection"\|val_best_augrc' "$HROOT/logs/stream_a.log" "$HROOT/logs/stream_b.log" | tail -n 40

if [[ ! -f "$SEL" ]]; then echo "[hardening] no reward selection; abort"; exit 1; fi
REWARD=$(python -c "import json; print(format(json.load(open('$SEL'))['reward'], 'g'))")

# ---- gym methods: reference (seeds 0-2) and the simple baseline
python -m method.assemble --name cnn_csf_reproduction --methods-root "$METHODS" \
  --runs "$RUNS/${REC}_r${REWARD}_s0" "$RUNS/${REC}_r${REWARD}_s1" "$RUNS/${REC}_r${REWARD}_s2" \
  --description "Deep Gamblers VGG-13, reward ${REWARD} (validation-selected), seeds 0-2, full CSF portfolio"
python -m method.assemble --name vgg13_ce_baseline --methods-root "$METHODS" --keep msr \
  --runs "$RUNS/${CE_REC}_s0" "$RUNS/${CE_REC}_s1" "$RUNS/${CE_REC}_s2" \
  --description "cross-entropy VGG-13, seeds 0-2, maximum softmax response only"

# ---- audit rows
python scripts/hardening/derive.py --runs-root "$RUNS" --out "$HROOT" --recipe "$REC" --ce-recipe "$CE_REC" \
  --cut-recipe "$CUT_REC" --short-recipe "$SHORT_REC"
echo "[hardening] $(date +%T) evaluating audit rows"
python -m eval.train.evaluate --methods-dir "$HROOT/methods" --output "$HROOT/scores_train_all.json" \
  --details "$HROOT/details_train_all.json" > "$HROOT/logs/eval_train_all.log" 2>&1
grep '^\[train\]' "$HROOT/logs/eval_train_all.log"
python -m eval.test.evaluate --methods-dir "$HROOT/methods" --output "$HROOT/scores_test_all.json" \
  --details "$HROOT/details_test_all.json" > "$HROOT/logs/eval_test_all.log" 2>&1
grep '^\[test\]' "$HROOT/logs/eval_test_all.log"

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
  python validate.py --post-design || true
else
  python -m eval.train.evaluate --methods-dir "$METHODS" --output "$HROOT/gym_scores_train.json" | tail -n 3
  python -m eval.test.evaluate --methods-dir "$METHODS" --output "$HROOT/gym_scores_test.json" | tail -n 3
fi
echo "[hardening] $(date +%T) finished"
