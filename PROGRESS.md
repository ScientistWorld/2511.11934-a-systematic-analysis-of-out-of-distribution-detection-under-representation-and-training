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
- GPU training/evaluation completed end-to-end, and the final scoring files pass `python validate.py --compare`.

## Results

- First test job (`1dfbe099-554`, 8 epochs, 30k train subset, 3k eval subset):
  - CIFAR-10 ID failure: best AUGRC 69.999; best detector MSR; accuracy 73.27%.
  - CIFAR-100 near-OOD: best AUGRC 243.567; best detector entropy.
  - SVHN mid-OOD: best AUGRC 237.980; best detector CTMmean.
  - Projection filtering: 1 selected detector improved, but mean delta was negative because most projected variants worsened.
- This reaches `method_runs` only. The ID failure metric is more than 10x worse than the paper's Table 2 value, so a stronger training run is required before claiming `core_claim`.
- Improved full-data job (`4114a524-60c`, 40 epochs, full CIFAR-10 train split, 5k eval subset):
  - CIFAR-10 ID failure: best AUGRC 13.912; best detector entropy; accuracy 89.72%.
  - CIFAR-100 near-OOD: best AUGRC 180.267; best detector GEN, matching the paper's observation that probabilistic scores are strong for ID/near settings.
  - SVHN mid-OOD: best AUGRC 161.941; best detector NNGuide, matching the paper's observation that feature/neighbor-aware scores can dominate under larger shifts.
  - CTMmean projection improved both compact OOD settings, but projection did not help every detector family.
- Final validated scores additionally report `mean_selected_delta = 1.752` for the CTMmean projection ablation and `improved_detector_count = 3.0`.
- Current milestone: `core_claim`.

## Remaining

- Higher milestones would require adding more of the paper's axes: TinyImageNet/iSUN/LSUN/Places/Textures OOD datasets, ViT fine-tuning, additional confidence losses, and more seeds.
- The compact environment is packaged and usable for future agents at the `core_claim` milestone.

## Issues

- The previous workspace did not contain a method implementation, evaluation code, or reference scores.
- The compact benchmark uses only public small datasets to keep the first reproduction within budget.
- The first classifier was undertrained for the paper-scale ID failure target; training has been upgraded before the next job.
- The CPU evaluation rerun initially failed because `global_proj_energy_augrc` was emitted but not declared in `reference.json`; the reference metrics were fixed and validation now passes.

## Deviations from Paper

- The paper evaluates many OOD datasets and both CNN/ViT training regimes. This compact reproduction starts with CIFAR-100 as near-OOD and SVHN as mid-OOD because they are public, small enough for fast iteration, and included in the paper's CIFAR-10 OOD suite.
- The paper's CNN setting uses a VGG-13 classifier. This reproduction uses a smaller VGG-style CNN trained from scratch to preserve the representation/classifier/confidence-scoring procedure while fitting the first job budget.
- The first job trains for fewer epochs and on a subset by default. This scales resources, not the procedure; the classifier is still trained from scratch and evaluated with the same confidence-ranking metric family.
