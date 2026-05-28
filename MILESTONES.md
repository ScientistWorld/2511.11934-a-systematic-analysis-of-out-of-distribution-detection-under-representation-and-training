# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-05-28 20:25] - method_runs
- Existing Deep Gamblers CNN pipeline runs end-to-end, but the compact ID failure score is not yet within the stricter validation tolerance for `core_claim`.
- Updated the next job to train a VGG-13-style CIFAR CNN with the same Deep Gamblers objective before regenerating scores.

### [2026-05-28 20:30] - method_runs
- Continuation audit found that `eval/` still computed confidence-score functions from logits/features, which made it too method-aware for a reusable gym.
- Moved confidence-score computation into `method/` artifacts; `eval/` now only loads saved confidence scores and computes metrics, and the next job regenerates scores from scratch.

## Stop Justification
- Not stopped; next action submits the stronger VGG-13 Deep Gamblers run.
