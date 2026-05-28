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
- First GPU test job completed end-to-end and passed `python validate.py --compare`.

## Results

- First test job (`1dfbe099-554`, 8 epochs, 30k train subset, 3k eval subset):
  - CIFAR-10 ID failure: best AUGRC 69.999; best detector MSR; accuracy 73.27%.
  - CIFAR-100 near-OOD: best AUGRC 243.567; best detector entropy.
  - SVHN mid-OOD: best AUGRC 237.980; best detector CTMmean.
  - Projection filtering: 1 selected detector improved, but mean delta was negative because most projected variants worsened.
- This reaches `method_runs` only. The ID failure metric is more than 10x worse than the paper's Table 2 value, so a stronger training run is required before claiming `core_claim`.

## Remaining

- Run the compute job end-to-end and inspect `scoring/scores.json`.
- If the classifier accuracy or AUGRC values are implausible, fix the training/evaluation issue and resubmit.
- After a valid run, compare against `scoring/reference.json` with `python validate.py --compare`.
- Run the improved training recipe with full CIFAR-10 training data, standard crop/flip augmentation, and a longer schedule.

## Issues

- The previous workspace did not contain a method implementation, evaluation code, or reference scores.
- The compact benchmark uses only public small datasets to keep the first reproduction within budget.
- The first classifier was undertrained for the paper-scale ID failure target; training has been upgraded before the next job.

## Deviations from Paper

- The paper evaluates many OOD datasets and both CNN/ViT training regimes. This compact reproduction starts with CIFAR-100 as near-OOD and SVHN as mid-OOD because they are public, small enough for fast iteration, and included in the paper's CIFAR-10 OOD suite.
- The paper's CNN setting uses a VGG-13 classifier. This reproduction uses a smaller VGG-style CNN trained from scratch to preserve the representation/classifier/confidence-scoring procedure while fitting the first job budget.
- The first job trains for fewer epochs and on a subset by default. This scales resources, not the procedure; the classifier is still trained from scratch and evaluated with the same confidence-ranking metric family.
