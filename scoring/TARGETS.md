# Evaluation Targets

All targets are computed by `eval/` from the submitted raw outputs (class scores and confidence columns) on the complete CIFAR-10 / CIFAR-100 / SVHN test sets, averaged over at least three independently trained runs. Per metric, the best submitted confidence column (by run-mean) is reported. Ties in confidence count against the method. A failed submission gets the worst value of every metric.

## Primary: cifar10_id_failure (weight 0.30)

Misclassified CIFAR-10 test images are the failures; correctly classified ones are accepted.

- **`best_augrc`** (lower is better, coefficient 1.0) — primary. Paper: 3.9132.
- **`best_aurc`** (lower is better, coefficient 0.25) — secondary risk-coverage view of the same ranking.
- **`classification_accuracy`** (higher is better, coefficient 0.2) — constraint: CIFAR-10 test accuracy of the submitted predictions.

## Primary: cifar10_near_ood (weight 0.35)

All CIFAR-100 test images (failures) against correctly classified CIFAR-10 test images.

- **`best_augrc`** (lower is better, coefficient 1.0) — primary. Paper (CIFAR-100 row): 163.4954.
- **`best_ood_auroc`** (higher is better, coefficient 0.35) — threshold-free separation of the same two sets.
- **`id_classification_accuracy`** (higher is better, coefficient 0.2) — constraint (defines the accepted CIFAR-10 images).

## Primary: cifar10_mid_ood (weight 0.35)

All SVHN test images (failures) against correctly classified CIFAR-10 test images.

- **`best_augrc`** (lower is better, coefficient 1.0) — primary. Paper (SVHN row): 287.3275.
- **`best_ood_auroc`** (higher is better, coefficient 0.35).
- **`id_classification_accuracy`** (higher is better, coefficient 0.2) — constraint.

## Constraints that are enforced by the evaluator

- At least three runs; every pair of runs must disagree on at least 0.5% of CIFAR-10 test predictions (independent training, not copies).
- Rows must be in pool order (`pool_digest`), class scores finite, 1–128 uniquely named confidence columns.

Constraints the evaluator cannot see (no OOD data in training/fitting, no test-file lookups, comparable model scale) are listed in `scoring/CONSTRAINTS.md` and are checked by review.
