#!/bin/bash
# Review: reference (Deep Gamblers, reward 10), flip-TTA and cross-entropy, seeds 0-2 from scratch,
# then the scored entries and the two probes (TTA and cross-entropy with the max-softmax score only).
set -u
R=results/cifar10_csf/_runs
T="python -m method.run_cifar10 --epochs 300 --pretrain-epochs 100 --cutout 16 --device cuda:0"
for s in 0 1 2; do
  $T --run-dir $R/v_dg_r10_s$s --loss deep_gambler --reward 10 --seed $s
  $T --run-dir $R/v_dg_r10_s${s}_tta --init-from $R/v_dg_r10_s$s/model.pt --tta-flip 1 --loss deep_gambler --reward 10 --seed $s
  $T --run-dir $R/v_ce_s$s --loss ce --seed $s
done
python -m method.assemble --name v_ref --runs $R/v_dg_r10_s0 $R/v_dg_r10_s1 $R/v_dg_r10_s2
python -m method.assemble --name v_better_tta --runs $R/v_dg_r10_s0_tta $R/v_dg_r10_s1_tta $R/v_dg_r10_s2_tta
python -m method.assemble --name v_ce_portfolio --runs $R/v_ce_s0 $R/v_ce_s1 $R/v_ce_s2
python -m method.assemble --name vprobe_tta_msr --runs $R/v_dg_r10_s0_tta $R/v_dg_r10_s1_tta $R/v_dg_r10_s2_tta --keep msr
python -m method.assemble --name vprobe_ce_tta_msr_free --runs $R/v_ce_s0 $R/v_ce_s1 $R/v_ce_s2 --keep msr
bash scripts/evaluate_test.sh
python redteam/review/vrank.py
