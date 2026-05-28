# Progress

## What Works

- Audited the inherited workspace. It contained documentation placeholders but no runnable method or evaluator.
- Implemented a compact reproduction of the paper's CIFAR-10 confidence-scoring benchmark:
  - CIFAR-10 classifier trained from scratch with a VGG-style CNN representation.
  - Confidence scoring functions covering probabilistic, logit, energy, feature-geometry, nearest-neighbor, distance-to-boundary, and reconstruction families.
  - Global PCA projection filtering ablation that recomputes confidence scores after feature reconstruction.
- Added portable data loaders for CIFAR-10, CIFAR-100, and SVHN.
- Added an independent evaluator in `eval/` that reads saved artifacts from `method/` and writes `scoring/scores.json`.
- Verified `scripts/download.sh` downloads or finds all required public data files.
- Verified Python source syntax with `python -m py_compile`.

## Results

- No reproduced scores yet. The first compute job is being submitted to train the compact CIFAR-10 classifier and evaluate the scoring functions.

## Remaining

- Run the compute job end-to-end and inspect `scoring/scores.json`.
- If the classifier accuracy or AUGRC values are implausible, fix the training/evaluation issue and resubmit.
- After a valid run, compare against `scoring/reference.json` with `python validate.py --compare`.

## Issues

- The previous workspace did not contain a method implementation, evaluation code, or reference scores.
- The compact benchmark uses only public small datasets to keep the first reproduction within budget.

## Deviations from Paper

- The paper evaluates many OOD datasets and both CNN/ViT training regimes. This compact reproduction starts with CIFAR-100 as near-OOD and SVHN as mid-OOD because they are public, small enough for fast iteration, and included in the paper's CIFAR-10 OOD suite.
- The paper's CNN setting uses a VGG-13 classifier. This reproduction uses a smaller VGG-style CNN trained from scratch to preserve the representation/classifier/confidence-scoring procedure while fitting the first job budget.
- The first job trains for fewer epochs and on a subset by default. This scales resources, not the procedure; the classifier is still trained from scratch and evaluated with the same confidence-ranking metric family.
