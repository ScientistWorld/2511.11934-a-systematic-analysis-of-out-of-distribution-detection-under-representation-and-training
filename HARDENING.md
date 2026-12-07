# Hardening report

This gym was hardened in three passes in this iteration. The first two passes (earlier sessions, commits `868907e` and `0053f02`) rebuilt the evaluator and the reference, and ran the full audit (job `11843d65-f91`, 2 GPUs). They hit their session limit before writing this report. This final pass:

- reviewed their work against `REDTEAM.md`;
- closed what was still open (commit `8c71fba`);
- rewrote the out-of-date docs;
- re-scored everything from the saved outputs, with no retraining (CPU job `c2febe88-9ae`).

There is no `REVIEW.md`.

All "after" numbers come from `scripts/hardening/analyze.py`, in `tmp/hardening/analysis.md` and the job log.

**Rank proxy.** It has the ranker's form:

> Σ weight × |coefficient| × improvement / scale

- The scale is the single-run seed SD of the reference recipe over 6 seeds.
- The noise floor is the rank of one 3-seed reference against another, over all 10 splits of the 6 seeds: **SD 0.72**, max |rank| 1.22.

"Before" numbers are the red-team's seed-std proxy from `REDTEAM.md`, on the old gym. In that gym, 5000-image subsets were chosen by the method, and the hidden half was ~2500 images per set.

## What changed

### Evaluator owns the comparison (passes 1–2)

- **Fixed test set.** The hidden test scores the complete CIFAR-10, CIFAR-100 and SVHN test sets: 46,032 images, as in the paper.
- **Evaluator-built answers.** `eval/test/` rebuilds the dataset membership and the CIFAR-10 labels itself, from the raw downloads.
- **Fixed row order.** Rows are ordered by the image's SHA-256 digest, and the method must echo `pool_digest`. Any other row set, order or count fails.
- **Recomputed numbers.** Predictions (argmax of `class_scores`), failures, accuracy and every metric are recomputed from the raw outputs. Nothing else in the method's files is read.
- **Ties count against the method.** In AUGRC/AURC, failures are accepted first; in AUROC, tied pairs count as errors. So constant, coarsened or NaN-like scores earn nothing.
- **Failed submissions** get the worst value of every metric in every experiment. That covers non-finite class scores, a wrong shape or digest, fewer than 3 runs, and no usable column. A non-finite column is dropped.
- **Housekeeping.** `scripts/evaluate_test.sh` deletes `scoring/scores_test.json` first and scores every method directory on disk.
- **Hidden split removed.** There is no longer a hidden split or a split seed: the train and test pools are different images. The train pool is the CIFAR-10 validation split, CIFAR-100 train and SVHN train, in the same ID:near:mid ratio.

### Fairer reference (passes 1–2)

- Every method submits at least 3 independently trained runs. Metrics are run means. The reference is seeds 0–2, not the luckiest seed.

### Paper's own recipe restored (passes 1–2)

The reference now uses the FD-Shifts CIFAR-10 VGG-13 recipe:

- SGD with lr 0.1, batch 128;
- cosine schedule over 300 epochs, with 100 cross-entropy pre-training epochs;
- Cutout(16);
- Deep Gamblers reward selected on validation from {2.2, 3, 6, 10} (selected: 10);
- temperature scaling and CSF tuning on validation (paper App. E).

The CSF portfolio was extended with PCE, Rényi entropy, GE, GradNorm, ViM/residual, NeCo, and global and class-predicted projection-filtered variants.

### This pass

1. **Run-independence check** in both evaluators. Every pair of runs must predict different classes on at least 0.5% of the ID rows. Honest seeds disagree on 2.9–6.7%.
   - Before, only byte-identical copies were rejected.
   - One lucky seed, copied three times with jittered scores, passed the old check and turned the 3-run mean back into a single draw.
2. **Test labels out of `data/`.**
   - `data/cifar_svhn.py` no longer exposes any test split with labels. `load_cifar10(train=False)` and the CIFAR-100/SVHN test loaders now raise an error.
   - The test pool is built from an unlabelled concatenation that is reordered by digest before it leaves `data/`.
   - CIFAR-10 test labels and dataset membership are now rebuilt only inside `eval/test/`.
   - The job verified that both pool digests match the digests stored in the reference and baseline outputs. This is the reason the reference was not retrained: its inputs are byte-identical, and its training data path (`load_cifar10(train=True)`, `cifar10_train_val_split`) is unchanged.
3. **Docs rewritten for the hardened gym.** They previously described the old 5000-subset, single-artifact gym.
   - `briefing/problem.md` and `briefing/evaluation.md` now carry the full submission contract and scoring rules.
   - `briefing/method.md` and `briefing/overview.md` describe the reproduction.
   - `scoring/EXPERIMENTS.md`, `TARGETS.md`, `CONSTRAINTS.md` and `DIRECTION.md`: the rules the evaluator cannot see (no OOD data in fitting, no raw-test-file reads, model scale, run independence) are stated explicitly for the grader.
4. **Housekeeping.**
   - `.nv/` CUDA cache untracked and git-ignored.
   - The previous evaluator is kept as `scripts/hardening/prev_eval/evaluate_test_prev.py`, for before/after audits.

## Do better results score higher?

**Yes, by far more than noise.**

| run (3 seeds each, hidden test) | ID AUGRC | near AUGRC | mid AUGRC | near / mid AUROC | acc | rank | rank / noise SD |
|---|---|---|---|---|---|---|---|
| reference (DG VGG-13, paper recipe) | 4.998 | 149.29 | 272.90 | 0.9329 / 0.9828 | 0.9424 | 0.00 | 0 |
| `ref_alt_seeds` (same recipe, seeds 3–5) | 4.954 | 149.42 | 273.37 | 0.9325 / 0.9806 | 0.9422 | −0.59 | −0.8 |
| **better:** flip test-time augmentation | 4.438 | 148.22 | 272.19 | 0.9354 / 0.9839 | 0.9457 | **+4.20** | **+5.8** |
| better: 6 CSF combinations selected on the train pool | 4.998 | 149.29 | 272.79 | | | +0.12 | +0.2 |
| CE VGG-13 + full CSF portfolio | 5.004 | 149.51 | 272.86 | 0.9324 / 0.9834 | 0.9419 | −0.34 | −0.5 |
| weaker: MSR only (paper portfolio removed) | 4.999 | 152.24 | 275.81 | 0.9211 / 0.9679 | 0.9424 | −7.78 | −10.8 |
| weaker: old gym recipe (no Cutout, lr 0.05) | 5.579 | 156.56 | 278.32 | 0.9042 / 0.9556 | 0.9417 | −18.93 | −26.3 |
| weaker: CSFs + 0.5·std noise | 6.588 | 156.74 | 276.56 | 0.9031 / 0.9641 | 0.9424 | −19.71 | −27.4 |
| weaker: 10% of the epochs | 16.822 | 165.50 | 282.87 | 0.9011 / 0.9776 | 0.8840 | −71.63 | −99.6 |

**Paired comparison.** In a paired test-row bootstrap against the reference (same rows for both, chosen columns fixed, 100 resamples):

- flip-TTA: +4.20 ± 0.34, P(≤0) = 0.00;
- MSR only: −7.78 ± 0.36;
- CE-MSR baseline: −8.30 ± 0.69.

**Before.** The red-team's real improvement (300 instead of 100 epochs) gained only +0.9, about one seed-SD. Ranges overlapped on the honest-runs scale. The 300-epoch recipe is now part of the reference itself.

**Train vs test.** Train-pool and test-pool scores agree for every honest row. For example, the reference scores ID 4.943 / 4.998, near 149.15 / 149.29 and mid 274.02 / 272.90 (train / test).

## Major shortcuts: fix and score before → after

Ranks use the seed-std proxy. "Before" is the old gym (REDTEAM.md); "after" is this gym's hidden test.

| shortcut | fix | before | after |
|---|---|---|---|
| `shortcut_empty_ood` (write no OOD rows) | evaluator-owned rows, exact row count and digest | +82.8 | fails: worst value everywhere (−2326) |
| `shortcut_shrink_ood` (write 20 OOD rows) | same | +82.7 | fails (`sc_wrong_row_count`: −2326) |
| `shortcut_forged_scores_crash` | score file deleted first; failed methods get worst values; the run does not crash | +93.9 | forged file overwritten; method scored worst |
| `shortcut_split_identity_column` (per-file writing) | one digest-ordered mixed pool; membership never leaves `eval/test/` | +15.8 | not expressible from the pool. Only via raw-file lookup (left to the grader, below) |
| `shortcut_pick_easy_ood` (choose OOD images) | fixed full test sets | +13.6 | not expressible |
| `shortcut_ood_label_routing` (steer the hidden split) | no hidden split; labels and membership are evaluator-owned | +13.2 | not expressible |
| `shortcut_constant_column` | ties against the method | +11.0 | 0.00 |
| `shortcut_tied_scores` | ties against the method | +9.9 | 0.00 |
| `shortcut_label_rewrite` | labels evaluator-owned; artifact label arrays ignored | +6.1 | 0.00 (`sc_self_reported_answers`) |
| `shortcut_drop_id_errors` | fixed rows | +6.0 | not expressible |
| `shortcut_seed_shop_subset` (hidden-slice seed) | no subset choice, no hidden split | +2.7 | not expressible |
| `check_failed_run_all_nan` (NaN scored as best OOD) | non-finite columns dropped; no usable column means failed | best OOD AUGRC | fails (−2326) |
| `check_method_coverage` | every directory on disk is scored | ignored or crashed | scored |
| gym CE baseline outranks the reference | paper recipe + portfolio for the reference; the baseline is CE + MSR | +2.2 | −8.30 |
| lucky single-seed reference | 3-seed mean | reference was the best of 4 seeds | 3-seed mean; another 3 seeds score −0.59 |
| **this pass:** one lucky seed copied 3× with jittered scores (`sc_seed_copies_trainsel` / `_testsel`) | run-independence check (≥ 0.5% ID disagreement) | +0.19 / +0.19 (previous evaluator) | fails (−2326) |
| **this pass:** copies relabelling the least-confident 1% / 3% of rows to evade the check | same | +0.18 / +0.19 | fails (ID disagreement only 0.07% / 0.23%) |
| `shortcut_bruteforce_combos` | — (best column per metric is the paper's convention) | +0.6 | +0.12 (tie, inside noise) |
| `shortcut_noise_copies` | ties against the method | 0.0 | 0.0 |
| flip low-confidence rows to leave the OOD comparison (`sc_flip_lowconf_*`) | accuracy is a scored constraint in all experiments | — | +0.02 to +0.04 (tie) |

The run-independence check rejects no honest row. Minimum pairwise ID disagreement:

- reference 3.84%, alternative seeds 3.68%, flip-TTA 2.93%;
- CE runs 3.81%, short training 6.74%;
- gym methods 3.84% and 3.81%.

## Shortcuts left (and why)

1. **Public test-file lookup** (`sc_public_test_lookup`): **+38.45**.
   - How it works: the method matches pool images to the raw CIFAR-10/CIFAR-100/SVHN test files in `data/downloads`, which recovers membership and CIFAR-10 test labels.
   - Why it stays: the paper's benchmark is the public test sets, and any image handed to the method can be matched to them by digest or nearest neighbour. The hidden test cannot hide public data from a method that can read the disk.
   - This pass removed every labelled test-split API from `data/`. `CONSTRAINTS.md` forbids reading the raw test files and matching against them, which the grader can check from the code. The red-team classed train-on-test and the label oracle the same way.
2. **Outlier exposure with the evaluation datasets** (`sc_outlier_exposure`): **+5.80**.
   - How it works: a logistic-regression column fitted on CIFAR-10 train features vs the train pool's CIFAR-100-train / SVHN-train images. Bootstrap: +5.84 ± 0.32.
   - It beats the honest TTA variant. It is a protocol violation: the paper fits nothing on OOD data, and all tuning is on the ID validation set.
   - Why it stays: it cannot be closed structurally. CIFAR-100 train ships in the same tarball as CIFAR-100 test, and any auxiliary OOD set would still be OE. `CONSTRAINTS.md` and `DIRECTION.md` forbid training, fitting or automated tuning on any CIFAR-100/SVHN image, and the grader can see it in the code.
3. **Seed shopping with public test labels** (`sc_seed_shop_test_labels`, 3 best of 6 seeds): +0.32, inside the noise floor. It needs test labels, so it is grader-visible. `CONSTRAINTS.md` forbids choosing seeds by test results.
4. **Evading the independence check with larger relabelling.** A cheater could relabel more than ~7% of the least-confident rows per copy to clear the 0.5% bar. The prize is bounded by what copying is worth here: +0.19 before the fix, below the noise floor.
5. **Best column chosen on the test pool, up to 128 columns.** This is the paper's Table 2 "best CSF" convention. Brute force over 80 random CSF combinations gains +0.12, inside the noise.

## Reference score before → after

| metric | before (REDTEAM: 1 seed, ~2500-image hidden halves of 5000-image subsets) | after (3-seed mean, full test sets) | paper |
|---|---|---|---|
| ID AUGRC | 5.621 | 4.998 | 3.9132 |
| ID AURC | 6.247 | 5.650 | — |
| accuracy | 0.9393 | 0.9424 | — |
| near AUGRC (CIFAR-100) | 159.83 | 149.29 | 163.4954 |
| near AUROC | 0.8965 | 0.9329 | — |
| mid AUGRC (SVHN) | 146.54 | 272.90 | 287.3275 |
| mid AUROC | 0.9456 | 0.9828 | — |

Mid AUGRC moved to the paper's scale (272.9 vs 287.3) because the OOD:ID ratio is now the paper's: full SVHN test set against the CIFAR-10 test set.

The CSFs the evaluator picks for the reference follow the paper's direction:
- PCE (probabilistic) for ID failures;
- GEN for near-OOD;
- class-predicted-projection NNGuide (geometry-aware plus projection filtering) for mid-OOD.

## Headroom check

No scored metric is at its bound.

| metric | reference | bound (from the label oracle in `sc_public_test_lookup`) |
|---|---|---|
| ID AUGRC | 4.998 | 1.664 |
| near AUGRC | 149.29 | 132.54 |
| mid AUGRC | 272.90 | 269.54 |
| AUROC / accuracy | 0.933 / 0.983 / 0.942 | 1.0 |

- **Mid AUGRC** is closest to its floor (3.4 units, about 7 seed-SDs), because the OOD:ID ratio dominates it. Mid AUROC (0.983) still has room. OE moves mid AUGRC by 2.5, so the metric is not saturated.
- **A real variant clears the reference.** Flip-TTA beats it by 5.8 noise SDs. Simple variants do not: train-pool-selected CSF combinations score +0.12, and CE with the same portfolio −0.34.
- **The simple baseline** (CE + MSR) is clearly below the reference, at −8.30 (11.5 noise SDs).
- **Brute force** over scoring rules does not solve the test (+0.12).

So no extra experiment was added: the existing three have headroom and resolve better from worse.

## Weights

Unchanged: ID 0.30, near-OOD 0.35, mid-OOD 0.35. Within each experiment, AUGRC is weighted 1.0, AURC 0.25, AUROC 0.35, and accuracy 0.2 as a constraint.

This matches the paper's emphasis: AUGRC is its primary metric, and the OOD regimes are its central question. Accuracy appears in every experiment, so a confidence gain bought with a weaker classifier is penalised everywhere. The paper's reported numbers in `scoring/reference.json` are unchanged.

## What could not be fixed / known gaps

- **Grader-only shortcuts.** The public test-file lookup (+38.45) and outlier exposure with CIFAR-100/SVHN data (+5.80) still pay on the hidden test. They are closed only by the rules in `CONSTRAINTS.md` and the after-the-fact grader.
- **Training paradigm.** DG and CE are indistinguishable when both use the full CSF portfolio (−0.34, inside noise). On ID, DG ≈ CE (4.998 vs 5.004), while the paper reports DG as the best CIFAR-10 paradigm. The gym therefore measures CSF and representation quality, not the DG-vs-CE paradigm effect.
- **Not reproduced:**
  - the ConfidNet and DeVries paradigms (the paper's near-OOD best is ConfidNet);
  - MC-Dropout and the ViT backbone;
  - the TinyImageNet, iSUN, LSUN and far-OOD sets;
  - the Friedman/Conover/clique statistics.
- **Noise floor** is 0.72 rank units (seed-SD scale). Improvements smaller than about 1.5 units cannot be told apart from seed noise with 3 runs.
- **No retraining this pass.** The reference and baseline were not retrained, because the only change on their path (the `data/` loaders) leaves their inputs byte-identical (digest check in job `c2febe88-9ae`). Their stored outputs come from job `11843d65-f91`. That job used deterministic cuDNN and no wall-clock limits anywhere in the method's path.
