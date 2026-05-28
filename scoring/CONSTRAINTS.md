# Scientist Constraints

## Problem Scope

The benchmark is CIFAR-10 confidence scoring for ID failure detection and near/mid OOD detection. The scientist must keep CIFAR-10 as the in-distribution label space and must not convert the task into open-set classifier training with explicit OOD classes.

## Data

Use only the benchmark-provided CIFAR-10 training/validation/test split for in-distribution training and tuning. OOD datasets are evaluation-only for the compact near/mid targets: CIFAR-100 and SVHN. OOD test labels or dataset identities may be used to compute metrics and group results, but not to train or tune confidence scores unless the benchmark explicitly provides a validation-only OOD split.

## Model Scale

Use the compact benchmark's provided CIFAR-10 classifier family and comparable parameter scale. Do not replace it with a substantially larger pretrained vision foundation model or an ensemble whose gain comes mainly from more parameters or external pretraining. The paper's question is confidence scoring under controlled representations, not whether a much larger classifier can make fewer mistakes.

## Evaluation Protocol

Report AUGRC for every target listed in `scoring/TARGETS.md`. For OOD metrics, compare OOD examples against only correctly classified CIFAR-10 test examples; CIFAR-10 misclassifications belong to the separate ID failure-detection target. Do not tune thresholds, hyperparameters, projection settings, or detector choices on the OOD test sets.

## Compliance Checklist

- [ ] CIFAR-10 is the only in-distribution training label space.
- [ ] CIFAR-10 test labels are used only for evaluation, not tuning.
- [ ] OOD datasets are not used as extra classifier training classes.
- [ ] Near-OOD uses CIFAR-100.
- [ ] Mid-OOD uses SVHN.
- [ ] OOD evaluation discards CIFAR-10 misclassifications and ranks OOD examples against correctly classified CIFAR-10 examples.
- [ ] All targets in `scoring/TARGETS.md` are reported with matching experiment names.
