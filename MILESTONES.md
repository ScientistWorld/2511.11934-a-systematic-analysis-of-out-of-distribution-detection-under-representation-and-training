# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-05-28 20:25] - method_runs
- Existing Deep Gamblers CNN pipeline runs end-to-end, but the compact ID failure score is not yet within the stricter validation tolerance for `core_claim`.
- Updated the next job to train a VGG-13-style CIFAR CNN with the same Deep Gamblers objective before regenerating scores.

### [2026-05-28 20:30] - method_runs
- Continuation audit found that `eval/` still computed confidence-score functions from logits/features, which made it too method-aware for a reusable gym.
- Moved confidence-score computation into `method/` artifacts; `eval/` now only loads saved confidence scores and computes metrics, and the next job regenerates scores from scratch.

### [2026-05-28 20:40] - core_claim_plus
- VGG-13 Deep Gamblers run completed with 93.58% CIFAR-10 accuracy and ID failure `best_augrc=5.9047`, within the configured 2x tolerance of the paper's 3.9132 CIFAR-10 target.
- Compact near/mid OOD settings also reproduced useful confidence ranking: CIFAR-100 `best_augrc=157.8386` versus paper 163.4954, and SVHN `best_augrc=146.4534` versus paper 287.3275.
- Projection filtering did not reproduce the selected CTMmean improvement in this compact run (`mean_selected_delta=-0.7822`), so secondary ablation claims remain open.

## Stop Justification
- Not stopped; next action adds a VGG-13 cross-entropy training baseline to expand the training-paradigm comparison.
