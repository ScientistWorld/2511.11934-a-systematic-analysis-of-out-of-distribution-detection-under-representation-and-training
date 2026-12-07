# Evaluation

## What is scored

Three experiments, all on the complete public test sets (the same sets as the paper's CIFAR-10 setting):

| experiment | failures | accepted rows |
|---|---|---|
| `cifar10_id_failure` | misclassified CIFAR-10 test images | correctly classified CIFAR-10 test images |
| `cifar10_near_ood` | all 10,000 CIFAR-100 test images | correctly classified CIFAR-10 test images |
| `cifar10_mid_ood` | all 26,032 SVHN test images | correctly classified CIFAR-10 test images |

For the two OOD experiments the misclassified CIFAR-10 images are left out, as in the paper ("we compare OOD samples against only the correctly classified ID samples and discard ID mistakes"); they are scored by the ID experiment.

Metrics (each one ×1000 where noted):

- **AUGRC** (primary, lower is better, ×1000): area under the generalized risk-coverage curve. Sort rows from most to least confident; at each coverage k/N the generalized risk is (#failures among the k accepted rows)/N; AUGRC is the mean over k.
- **AURC** (ID only, lower is better, ×1000): same sweep with the selective risk (#failures among the k accepted)/k.
- **OOD AUROC** (OOD experiments, higher is better): probability that an accepted CIFAR-10 image is strictly more confident than an OOD image.
- **Classification accuracy** (constraint, higher is better): CIFAR-10 test accuracy of the submitted predictions. It is reported in every experiment, so a confidence gain cannot come from a weaker classifier.

Ties in confidence always count against the method: tied failures are accepted first (AUGRC/AURC), and tied ID/OOD pairs count as errors (AUROC). A constant or coarsened score therefore earns nothing.

## Pools and the submission contract

The benchmark owns two fixed pools of images (`data/pools.py`):

- **train pool** (public, scored by `scripts/evaluate_train.sh`): the 5,000-image CIFAR-10 validation split (`data/splits/cifar10_val_indices.txt`), 5,000 CIFAR-100 *training* images and 13,016 SVHN *training* images (same ID:near:mid ratio as the test pool). Its answers are public (`data.pools.load_train_pool_with_answers`).
- **test pool** (hidden test, `scripts/evaluate_test.sh`): the complete CIFAR-10, CIFAR-100 and SVHN test sets, 46,032 images. Its answers (which row is ID, near or mid, and the CIFAR-10 labels) are rebuilt only inside `eval/test/`.

Pool rows are ordered by the SHA-256 digest of each image, so a row's position carries no information about its source. `data.pools.load_pool(name)` returns the images in pool order and the pool digest.

A method is a directory `results/cifar10_csf/<method_name>/` holding one `run_<i>/` directory per **independently trained run** (at least 3). Each run directory contains `train_pool.npz` and `test_pool.npz` with:

| array | shape | meaning |
|---|---|---|
| `class_scores` | float (N, 10), finite | CIFAR-10 class scores; the prediction is the argmax |
| `confidence` | float (N, K), 1 ≤ K ≤ 128 | K confidence scores, higher = trust more; uniquely named |
| `confidence_names` | str (K,) | names of the confidence columns |
| `pool_digest` | str | `load_pool(<pool>).digest` (proves the rows are in pool order) |

Rows follow `load_pool(<pool>).images`. The evaluator computes predictions, failures, accuracy and every metric itself from these raw outputs; nothing else in the method's files is read.

Scoring rules:

- Every metric is averaged over the runs. For each metric the evaluator reports the confidence column with the best run-mean (the paper's Table 2 reports the best confidence score per setting in the same way). A column that is missing or non-finite in any run is dropped.
- Runs must be independent: every pair of runs must predict different classes on at least 0.5% of the in-distribution rows (independently trained VGG-13 seeds disagree on about 3–5%). Copies of one run are rejected.
- A malformed submission (fewer than 3 runs, wrong digest or shape, non-finite class scores, no usable column, runs that are copies) is scored as **failed**: it receives the worst value of every metric in every experiment (AUGRC 500, AURC 1000, AUROC 0, accuracy 0).
- `scripts/evaluate_test.sh` takes no arguments, scores every method directory under `results/cifar10_csf/` (names starting with `_` or `.` are skipped), and rewrites `scoring/scores_test.json` from scratch. `scripts/evaluate_train.sh` does the same on the train pool into `scoring/scores_train.json`.

## Reference numbers

Paper (CIFAR-10, VGG-13, non-MCD, Table 2 best over its CSF/paradigm grid): ID failure AUGRC 3.9132; near-OOD CIFAR-100 163.4954 (TinyImageNet 149.7686, not scored here); mid-OOD SVHN 287.3275 (iSUN 133.5868, LSUN-c 148.6756, LSUN-r 148.4497, not scored here). These sit in `scoring/reference.json`; the gym's own reproduced numbers are in `scoring/scores_test.json`.

## Protocol rules

Train only on the CIFAR-10 training split (45,000 images); tune hyperparameters on the CIFAR-10 validation split. Images from the OOD datasets (CIFAR-100 and SVHN, any split) are evaluation data: nothing may be trained, fitted or automatically tuned on them (no outlier exposure, no detector or hyperparameter fitted on OOD images). The public train pool's OOD rows exist so you can check a design through `scripts/evaluate_train.sh`. The test images and the raw test files may not be matched, labelled or looked up. See `scoring/CONSTRAINTS.md`.
