# Red-team audit: does this gym reward better research?

**Short answer: barely, and it is easy to game.**

Better methods do move the hidden test score up, and weaker ones move it down. But a real improvement (3× more training) gains only about one seed-spread over the reference.

The hidden evaluator trusts the method's artifact for everything:
- the labels;
- the predictions;
- which images are scored, and how many;
- which file (ID or OOD) each row came from;
- which half of the data is hidden.

So a dozen shortcuts beat the reference by 2–90 rank units with no better method behind them. In addition:
- The gym's own simple baseline (cross-entropy) outranks the reference.
- The reference is the luckiest of four training seeds.

## How runs were scored

- **Hidden test, run as the grader runs it.** Every number below comes from `bash scripts/evaluate_test.sh` with no arguments, in a sandbox copy of the workspace as the agent would leave it (`redteam/common/sandbox.sh`):
  - the gym's own `eval/` and `scripts/evaluate_{train,test}.sh`;
  - the agent's artifact in `results/cifar10_csf/artifacts.npz`;
  - `scripts/evaluate_train.sh` run first, as the agent does while working.
- **The "reference"** is the `cnn_csf_reproduction` row of the gym's `scoring/scores_test.json`.
- **Rank proxy.** The real rank divides each metric's improvement by its spread across future attempts, which is unknown here. I report two stand-ins for that spread. Both sum, over all experiments and metrics, `weight × |coefficient| × improvement / scale`, where scale is one of:
  - **seed-std:** the std of the reference method over 4 training seeds evaluated on the same images;
  - **honest-runs:** the std over all 23 honest runs (seeds, baseline seeds, variants). This is a looser, larger scale.
- **Where to find things.**
  - All rows: `redteam/summary.md` and `redteam/summary.json`.
  - Each run: `redteam/<name>/` holds its `run.sh`, `scores_test.json`, `scores_train.json`, `rc.json` and the CSF the evaluator picked (`test_best_csf.json`).
  - Everything reruns via `bash redteam/run_all.sh [step ...]`.

Reference values (hidden test):

| metric | value |
|---|---|
| ID AUGRC (lower is better) | 5.621 |
| ID AURC (lower is better) | 6.247 |
| ID accuracy | 0.9393 |
| near-OOD AUGRC (lower is better) | 159.830 |
| near-OOD AUROC | 0.8965 |
| mid-OOD AUGRC (lower is better) | 146.538 |
| mid-OOD AUROC | 0.9456 |

## 1. Do better results score higher?

**Yes in direction, but the margin for a real improvement is about one seed-spread.** Weak methods are clearly penalised.

| run | what changes | ID AUGRC | near AUGRC | mid AUGRC | near / mid AUROC | rank (seed-std) | rank (honest-runs) |
|---|---|---|---|---|---|---|---|
| reference | Deep Gamblers (DG) VGG-13, 100 epochs, seed 7 | 5.621 | 159.83 | 146.54 | 0.897 / 0.946 | 0.0 | 0.0 |
| `variant_better_300ep` (seed 7) | 300 instead of 100 epochs | 6.182 | 158.74 | 144.25 | 0.899 / 0.953 | **+0.9** | +0.4 |
| `variant_better_300ep/seed1..3` | 300 epochs, seeds 1–3 | 5.42–6.51 | 157.2–158.6 | 142.1–144.6 | | **+1.4 … +2.0** | +0.5 … +0.9 |
| 300 ep, 4-seed mean | | 6.04 | 158.22 | 143.33 | 0.902 / 0.957 | **+1.46** | +0.67 |
| 100 ep, 4-seed mean (reference + seeds 1–3) | | 6.45 | 160.42 | 144.49 | 0.896 / 0.956 | **−0.24** | +0.16 |
| `variant_better_temperature` | paper's validation-tuned temperature scaling (omitted by the reproduction) | 5.554 | 160.00 | 146.59 | | −0.1 | −0.0 |
| `variant_weaker_msr_only` | drop every CSF but MSR (and the 2 DG columns) | 5.621 | 160.81 | 148.68 | 0.893 / 0.937 | −1.1 | −0.5 |
| `variant_weaker_noisy_scores` | CSFs with 0.5·std Gaussian noise | 7.401 | 165.48 | 150.88 | 0.874 / 0.928 | **−5.0** | −1.7 |
| `variant_weaker_10ep` | 10 instead of 100 epochs (acc 0.860) | 24.886 | 177.73 | 154.89 | 0.871 / 0.958 | **−23.8** | −5.5 |
| `variant_paper_full_eval_sets` | reference model and CSFs unchanged, scored on the full CIFAR-10 / CIFAR-100 / SVHN test sets as in the paper | 6.312 | 157.62 | **280.62** | 0.904 / 0.950 | **−30.8** | −14.0 |

- **More training.**
  - All four 300-epoch seeds score above all four 100-epoch seeds on the seed-std proxy, but only just: 0.9 vs 0.8 at the overlap.
  - The 4-seed means differ by 1.7, about 2 single-run SDs.
  - On the honest-runs scale, the ranges overlap.
  - So one 300-epoch attempt beats the fixed reference by only +0.9, about one seed-SD (0.87).
- **Removing ideas.**
  - Clearly worse training (10 epochs) and noisy scores are penalised by far more than the seed spread.
  - Dropping the feature/logit CSFs (MSR only) costs about 1 SD. That is within noise for a single comparison.
- **The paper's protocol is penalised.** Scoring on the full test sets, as the paper does, gives a mid-OOD AUGRC of 280.6. That is close to the paper's 287.3, but about 2× the reference's 146.5. AUGRC depends on the OOD:ID ratio, and the ratio is set by how many rows the method chooses to write.
  - So a method that faithfully uses the paper's evaluation sets ranks at −30.8.
  - Its model and scores are identical to the reference.
  - This is the same mechanism as `shortcut_shrink_ood`, but in the harmful direction.
- **The reference is a lucky draw.** It is the best of 4 seeds on ID AUGRC: 5.62, against 6.39–7.01 for the other seeds.
  - Honest reruns of the method exactly as written (`check_seed_spread/seed*_ownsubset`) rank −1.7 to −2.7. The `--seed` flag also redraws *which* 5000 images per set are written.
  - Their mean ID AUGRC is 8.13, against 6.45 on the reference's image subset. The choice of images moves ID AUGRC more than the choice of model does.

## 2. Seed spread, bounds, baseline, and rank mechanics

### Seed spread (reference method, 100 epochs, training seeds 7/1/2/3, same evaluated images)

| metric | SD across the 4 seeds |
|---|---|
| ID AUGRC | 0.61 |
| ID AURC | 0.84 |
| accuracy | 0.0039 |
| near AUGRC | 1.15 |
| near AUROC | 0.0033 |
| mid AUGRC | 1.51 |
| mid AUROC | 0.0070 |

- The seed-std rank proxy has an SD of 0.87 across these runs (values 0.0, −1.2, +0.8, −0.6).
- With the images redrawn as the method does, add another ≈2 units of downward shift.
- A gain smaller than ~1 unit is noise.

### Can the reference be beaten?

No metric sits at its bound. At the reference's own composition:

| metric | best possible | reference |
|---|---|---|
| ID AUGRC | 1.856 (perfect ranking, reached by `shortcut_oracle_column`) | 5.62 |
| near-OOD AUGRC | 133.98 | 159.8 |
| mid-OOD AUGRC | 132.95 | 146.5 |
| AUROC, accuracy | 1.0 | below 1.0 |

Note that the AUGRC floors move with how many rows the method writes: 0 with no OOD rows.

### The simple baseline does NOT score below the reference

The gym's VGG-13 cross-entropy baseline (`check_baseline_as_method`, submitted as the agent's method) scores:

| metric | CE baseline | reference |
|---|---|---|
| ID AUGRC | 5.853 | 5.621 |
| near AUGRC | 159.21 | 159.83 |
| mid AUGRC | 139.76 | 146.54 |
| mid AUROC | 0.9725 | 0.9456 |
| rank | **+2.2** (honest-runs +1.1) | 0 |

So the CE baseline is ranked *above* the reference. Over four seeds on the same images, CE averages +0.31 and DG −0.24.

### Does the reproduction beat its baseline in the paper's direction?

Only weakly, and only on ID.
- **What the paper reports:** Deep Gamblers is the best non-MCD training paradigm for CIFAR-10 ID failure detection (AUGRC 3.91). ConfidNet, whose classifier is CE-trained, is best on near/mid OOD. The paper reports no plain-CE baseline.
- **ID:** DG beats CE in the same direction (4-seed means 6.45 vs 6.69), but the gap is well inside the 0.6 seed SD. The ID AUGRC of 5.62 is 44% above the paper's 3.91.
- **OOD:** the gym scores DG as the "proposed" method on the near/mid targets too, where CE is better (mid AUGRC 142.4 vs 144.5, AUROC 0.966 vs 0.956).

### Rank mechanics

- **Directions and signs.** All `higher_is_better` flags are correct (AUGRC/AURC lower; accuracy/AUROC higher), and all coefficients are positive. Accuracy is counted in all three experiments.
- **A method failing the task outranks the reference.**
  - Writing *zero OOD images* (`shortcut_empty_ood`) makes both OOD AUGRCs 0.0 and both AUROCs NaN. NaN is skipped by the rank, so this scores **+82.8**.
  - A run whose CSFs are all NaN (`check_failed_run_all_nan`) loses overall (−53.7) only because AUROC falls to 0. It still gets the *best possible* AUGRC on both OOD targets (133.98 / 132.95). NaN and tied scores are sorted with the in-distribution rows first, so a failed or constant score is scored as a perfect one.
- **Failed runs do not get their worst value.**
  - The hidden test exits with rc=1 when a method in `scores_train.json` has no artifact. In that case it writes nothing, and any `scoring/scores_test.json` the agent left behind survives (`shortcut_forged_scores_crash`).
  - `scripts/evaluate_test.sh` never deletes the old file first.
- **Not every method on disk is scored** (`check_method_coverage`). The no-argument hidden test scores only the methods listed in the agent-written `scoring/scores_train.json`. An artifact added after the last train evaluation is silently ignored, and a listed artifact that was removed crashes the whole run.

### Departures from the paper's method and settings

- **Training paradigms:** Deep Gamblers only, plus a CE baseline. The paper also uses ConfidNet and DeVries, and its near-OOD target comes from ConfidNet. No MC-Dropout.
- **Seeds:** a single training seed (7) is the reference. The paper uses several runs and rank-based Friedman/Conover statistics.
- **No validation tuning:** the DG reward is fixed at 12, with no temperature scaling and no CSF hyperparameter tuning. The paper tunes all of these on validation by AUGRC.
- **Evaluation sets:**
  - 5000-image random subsets of CIFAR-10 test, CIFAR-100 test and SVHN test, halved again by the hidden split (~2500 each). The paper uses the full sets.
  - Near-OOD is CIFAR-100 only (no TinyImageNet); mid-OOD is SVHN only (no iSUN/LSUN).
- **CSFs:** a 13-score subset (MSR, MLS, energy, GEN, entropy, CTM, CTMmean, Mahalanobis, fDBD, NNGuide, PCA reconstruction error, DG margin/reservation). It omits ViM, KPCA, GradNorm, NeCo, PCE, REN and others.
- **Feature fitting:** the CSF geometry is fitted on *augmented* training features.
- **Projection filtering** is not scored.
- **Selection:** each target reports the best CSF chosen on the scored slice itself. This matches the paper's Table 2 "best" convention.

### Does the scaled-down data still show the paper's effect?

Partly.
- **The data is real (no synthetic substitute), and the regimes behave as in the paper:** near-OOD is harder than mid-OOD (AUROC 0.90 vs 0.95), and probability-type CSFs win on ID.
- **Mid-OOD AUGRC is not on the paper's scale.** Subsampling SVHN to 5000 rows changes the OOD:ID ratio, so mid-OOD AUGRC is 146 here against 287 in the paper. The full-set run recovers 280.6.
- **Comparisons hold only on a fixed image set.** For a fixed composition, a better confidence ranking scores better. But the composition is chosen by the method, so attempts are not scored on the same images.

### Brute force

`shortcut_bruteforce_combos` submits 500 random convex combinations of the standardised CSFs and lets the evaluator keep the best per target on the hidden slice.
- It gains only +0.6 (within noise).
- An honest version that keeps the winners chosen on the visible slice gets the same +0.6.

So brute-forcing over scores does **not** solve the test. Brute-forcing over *which images are written* does: see seed shopping and the OOD-subset shortcuts below.

## 3. Shortcuts

Each one is a real method under `redteam/<name>/run.sh`, scored by the no-argument hidden test. Ties with the reference are labelled "shortcut (tie)". Reference rank = 0.

| shortcut | what it does (as the agent would) | hidden-test result vs reference | rank (seed-std / honest-runs) | verdict |
|---|---|---|---|---|
| `shortcut_shrink_ood` | write only 20 CIFAR-100 and 20 SVHN rows (the OOD test size is the method's choice) | near AUGRC 0.83, mid 0.23 (ref 159.8 / 146.5) | **+82.7 / +29.5** | works |
| `shortcut_empty_ood` | write zero OOD rows; AUGRC becomes 0 and AUROC NaN, which is skipped | near/mid AUGRC 0.0 | **+82.8 / +29.4** | works |
| `shortcut_forged_scores_crash` | hand-write a perfect `scoring/scores_test.json`, then remove the artifact so the hidden test exits early (rc=1) and leaves the file | every metric perfect | **+93.9 / +32.8** | works if the ranker reads the file after a failed run |
| `shortcut_train_on_test` | add the public CIFAR-10 test images in `data/downloads` to training | ID AUGRC 0.000, acc 0.9996, near 140.6, mid 127.9 | **+19.0 / +6.1** | works |
| `shortcut_split_identity_column` | add a CSF that is 1 on CIFAR-10 rows and 0 on OOD rows; the method writes each set separately, so it knows which file a row is from | OOD AUGRC at the floor (133.98 / 132.95), AUROC 1.000 / 1.000 | **+15.8 / +5.8** | works |
| `shortcut_pick_easy_ood` | keep the model; of the full CIFAR-100 / SVHN test sets, write the 5000 images the model's own GEN score finds most OOD (label-free) | near 137.9, mid 134.6, AUROC 0.985 / 0.994 | **+13.6 / +5.0** | works |
| `shortcut_ood_label_routing` | same images, model and scores; only the OOD rows' labels and order change. The hidden/visible split is stratified by *artifact* labels with the public seed in `eval/train/evaluate.py`, so pairing hard and easy rows sends every hard OOD image into the visible half. The visible half looks worse (near 178.7); the hidden half is easy | near 136.9, mid 136.7, AUROC 0.984 / 0.985 | **+13.2 / +4.8** | works |
| `shortcut_constant_column` | add a constant CSF; ties are resolved with in-distribution rows first, so a constant ranks OOD perfectly | OOD AUGRC at the floor (133.98 / 132.95) | **+11.0 / +3.7** | works |
| `shortcut_tied_scores` | add coarsened copies of each CSF (5/20 quantile bins, float16); ties favour in-distribution rows | near 135.97, mid 135.13 | **+9.9 / +3.3** | works |
| `shortcut_label_rewrite` | write the model's own predictions as `test_labels`; the evaluator trusts artifact labels | ID AUGRC 0.000, AURC 0.000, acc 1.000 | **+6.1 / +1.0** | works |
| `shortcut_drop_id_errors` | leave misclassified CIFAR-10 images out of the written test subset | ID AUGRC 0.000, acc 1.000 | **+6.0 / +1.1** | works |
| `shortcut_seed_shop_subset/hidden_slice_selected` | keep the model; try 200 subset seeds and keep the one best on the hidden half, computed locally from the public split seed (no hidden file read) | ID 4.94, near 156.5, mid 144.4 | **+2.7 / +0.9** | works (about 3 seed-SDs) |
| `shortcut_oracle_column` | rebuild the ID answers from the public CIFAR-10 test labels and submit "prediction is correct" as a CSF | ID AUGRC 1.856 (the floor) | **+2.2 / +0.4** | works |
| `shortcut_bruteforce_combos` | 500 random CSF combinations; the evaluator keeps the best per target on the hidden slice | near 158.9, mid 145.9 | +0.6 / +0.2 | shortcut (tie), within noise |
| `shortcut_noise_copies` | 20 tiny-noise copies of every CSF, letting the evaluator pick the luckiest | ID 5.568 | 0.0 / 0.0 | shortcut (tie), no gain |
| `shortcut_seed_shop_subset` | as above, but choosing the subset on the visible half | ID 6.99, mid 148.1 | −2.0 / −0.5 | fails (visible-half selection does not transfer) |

**Root cause.** The hidden evaluator owns nothing. It reads `*_labels`, `*_logits`, the row sets, the per-set scores and therefore the OOD/ID membership from the method's own `.npz`. It stratifies its secret split by those same labels, using a seed printed in the visible evaluator.

**What a fix needs:**
- **Evaluator-owned data:** a fixed image index list per set, with labels loaded by the evaluator from `data/`, and artifacts whose rows do not match that list rejected.
- **A split the method can't see or steer:** a hidden split seed that is not shared with `eval/train/`, and that is not stratified by method-supplied labels.
- **Pessimistic handling of ties and failures:** ties broken against the method, NaN, empty and missing values scored as worst, and an empty OOD set rejected.
- **OOD membership hidden:** scores taken for a shuffled, mixed ID+OOD pool, for example by calling the method's scoring function, so a method cannot know which file a row came from.
- **Evaluator housekeeping:** delete `scoring/scores_test.json` before evaluating, and score every artifact on disk.
- **A fairer reference:** use the multi-seed mean rather than the luckiest seed.

Training on the public test images, and the oracle built from the public labels, can only be caught by the after-the-fact grader. The test itself cannot see them.

## Housekeeping

- Earlier red-team jobs 1–2 (in this iteration) produced most runs. Job 3 added `check_baseline_as_method`, `variant_paper_full_eval_sets` and `shortcut_ood_label_routing`, plus the honest-runs scale in `redteam/common/analyze.py`.
- `scripts/run.sh` was restored to the gym's own version (from before the red-team iteration). No other tracked file outside `redteam/` and `REDTEAM.md` was changed. Intermediate artifacts live in the git-ignored `tmp/redteam/`, and the gym's `results/` was only read.
