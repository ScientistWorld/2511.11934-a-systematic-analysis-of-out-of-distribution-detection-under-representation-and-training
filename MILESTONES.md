# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-05-28 20:02] - method_runs
- Existing CE-trained compact CIFAR-10 CSF pipeline runs end-to-end and writes method artifacts plus `scoring/scores.json`.
- Static validation passes, including method/eval separation.
- Submitting a Deep Gamblers run to target the paper-matched training paradigm before claiming `core_claim`.

### [2026-05-28 20:04] - method_runs
- Audited the previous jobs and found the checked-in artifact is still CE-trained (`loss=ce`, 10-way classifier), while the intended paper-matched run must produce an 11-way Deep Gamblers artifact.
- Changed method defaults to Deep Gamblers and added a run-script artifact check so the job fails if the wrong training paradigm is scored.

### [2026-05-28 20:09] - method_runs
- Reviewed job `8a008724-f29`: the Deep Gamblers pipeline executed and evaluated, but the classifier collapsed to reservation with 14.12% test accuracy and ID best AUGRC 415.215.
- Fixed the Deep Gamblers objective so reservation receives payout `reservation / reward` instead of being added directly, and added a run-script accuracy guard to reject trivial classifiers.

### [2026-05-28 20:16] - method_runs
- Reviewed job `9b99005d-ee3`: the modified loss avoided full reservation collapse but remained too weak at 47.01% test accuracy and ID best AUGRC 144.525, so the guard correctly failed the job.
- Re-read Appendix A.2.3 and restored the paper's exact Deep Gamblers wealth `reward * p_y + reservation`; the next run uses tuned reward 12.0 to keep the paper objective while discouraging early all-abstention.
