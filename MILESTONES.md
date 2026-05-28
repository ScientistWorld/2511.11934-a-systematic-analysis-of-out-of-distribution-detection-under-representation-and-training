# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-05-28 19:38] - none
- Audited inherited workspace; no real method/evaluation implementation was present.
- Implemented compact CIFAR-10 confidence-scoring benchmark code and independent evaluator.
- Downloaded required public datasets and prepared a first compute job; no end-to-end result has completed yet.

### [2026-05-28 19:46] - method_runs
- First GPU test job completed with exit code 0.
- The method trained a CIFAR-10 classifier, wrote artifacts, ran independent evaluation, and passed `python validate.py --compare`.
- Results supported some qualitative ranking behavior but ID AUGRC was more than 10x the paper reference, so the reproduction is not yet `core_claim`.

### [2026-05-28 19:52] - method_runs
- Improved full-data GPU job completed with exit code 0 and raised CIFAR-10 test accuracy to 89.72%.
- The detector ranking now matches the paper's core qualitative pattern in the compact benchmark: probabilistic scores lead ID/near-OOD and NNGuide leads SVHN mid-OOD.
- A scoring cleanup for the projection ablation is pending a CPU evaluation rerun before promoting the milestone.

## Stop Justification
