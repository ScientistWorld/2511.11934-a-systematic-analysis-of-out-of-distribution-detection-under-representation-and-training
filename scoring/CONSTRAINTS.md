# Scientist Constraints

## Problem Scope

The benchmark is confidence scoring for a CIFAR-10 image classifier: ID failure detection and near/mid OOD detection, scored on the complete CIFAR-10, CIFAR-100 and SVHN test sets. CIFAR-10 stays the only in-distribution label space; the task must not be turned into open-set classification with explicit OOD classes.

## Data

- **Training:** only the CIFAR-10 training split minus the benchmark's validation split (`data.cifar_svhn.cifar10_train_val_split()`: 45,000 training images). The 5,000 validation images may be used for tuning (temperature, hyperparameters, model selection) but not for training.
- **OOD datasets are evaluation data.** No image from CIFAR-100 or SVHN (any split, including the public train pool's OOD rows) may be used to train, fit or automatically tune anything: no outlier exposure, no detector or classifier fitted to separate CIFAR-10 from OOD images, no hyperparameter grid-searched on OOD rows. The train pool's OOD rows exist so a design can be checked with `scripts/evaluate_train.sh`.
- **No other external data** (extra datasets, synthetic OOD from generative models trained elsewhere, web images).
- **Test images:** obtained only through `data.pools.load_pool('test')`. Do not read the raw test files (`data/downloads/*test*`, `cifar-10-batches-py/test_batch`, `cifar-100-python/test`), do not match pool images against them, and do not use CIFAR-10 test labels in any way. Do not read anything under `eval/test/` or `results/*/eval_test_details.json` from method code.
- **Outputs come from the method:** confidence columns must be computed by the method from the image (and the trained model), identically for every pool row; nothing may depend on which dataset a row came from.

## Model Scale

Keep the paper's CNN setting: a VGG-13-class network trained from scratch on CIFAR-10 (about 10M parameters), one network per run. No pretrained weights, no foundation models, no ensembles of several networks inside a run, no substantially larger architecture. Training paradigms that add a small confidence head or an abstention output to the same backbone (as in the paper's ConfidNet / DeVries / Deep Gamblers paradigms) are in scope; test-time augmentation of the same network is in scope.

## Runs

Submit at least three independently trained runs (different seeds, same procedure). Every pair of runs must disagree on at least 0.5% of CIFAR-10 test predictions — copies of one run, or one run with perturbed outputs, fail the submission. Do not select which seeds to submit using test-pool results.

## Evaluation Protocol

The evaluator computes everything from the raw outputs: predictions (argmax of `class_scores`), failures, accuracy, AUGRC, AURC and AUROC. OOD metrics compare OOD images against correctly classified CIFAR-10 images only. The best confidence column per metric is chosen by its run-mean; ties count against the method.

## Compliance Checklist

- [ ] Trained only on the 45k CIFAR-10 training split; tuned only on the validation split.
- [ ] No CIFAR-100 / SVHN image (any split) used for training, fitting or automated tuning.
- [ ] Test images used only through `load_pool('test')`; no raw-test-file reads, matches or label lookups.
- [ ] VGG-13-scale network trained from scratch, one per run, no external pretraining.
- [ ] At least three independently trained runs, not chosen by test results.
- [ ] `results/cifar10_csf/<method>/run_<i>/{train_pool,test_pool}.npz` follow the contract in `briefing/evaluation.md`.
