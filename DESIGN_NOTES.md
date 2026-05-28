# Design Notes

## Checks Performed

- Read `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. The train script calls `eval.train.evaluate` and writes `scoring/scores_train.json`; the test script calls `eval.test.evaluate` and writes `scoring/scores_test.json`.
- Checked for hardcoded method defaults in the split scripts. Both scripts discover artifacts from `results/cifar10_csf` when no single artifact is provided.
- Checked train/test leakage with `rg` for cross-imports. The only `eval.train` and `eval.test` references are the intended shell entry points.
- Checked that `scoring/scores_train.json` and `scoring/scores_test.json` do not exist.
- Ran `bash -n` on both split scripts and JSON validation on `scoring/reference.json`.
- Ran `python validate.py --reference-only`; it passed, with the runtime concern noted below.

## Changes Made

- Added ID `best_aurc` plus per-detector ID AURC metrics to both train and test evaluators. This makes it harder to optimize only the generalized risk-coverage metric while degrading selective risk behavior.
- Added OOD AUROC metrics and `best_ood_auroc` to both OOD experiments in both train and test evaluators. This triangulates the OOD ranking claim with an independent threshold-free separation metric.
- Removed `best_is_probabilistic` and `best_is_geometry_aware` from the train/test scoring contract. Those flags rewarded detector family identity rather than scientific performance and were easy to game.
- Removed the optional train/test projection-ablation output path after dropping that experiment from `scoring/reference.json`; the default split scripts never emitted it, so leaving it in the schema created a coverage mismatch.
- Reweighted the three remaining split experiments to sum to 1.0 and added the required `description` field to every metric in `scoring/reference.json`.

## Runtime Concerns For Next Iteration

- `validate.py --reference-only` warns that `eval/train/evaluate.py` and `eval/test/evaluate.py` might be detached because they use `np.random.default_rng` for deterministic slicing. I inspected this statically: both evaluators read method-produced `.npz` artifacts and only generate split indices, not model outputs. The runner should still verify with real artifacts that changing a method artifact changes both train and test scores.
- Existing `scoring/scores.json` was not updated in this design-only pass, per instruction. It may contain older metrics removed from the train/test split contract.
- The new AUROC and AURC fields require the same score arrays already required for AUGRC. If an artifact omits a named score, the evaluator keeps optional metric behavior for that score; runner iteration should confirm the produced artifacts contain the intended detector names.
