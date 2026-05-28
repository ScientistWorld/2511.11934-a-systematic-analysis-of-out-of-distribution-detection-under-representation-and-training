# Verification Report

## Initial Assessment

The workspace claimed `core_claim_plus`. That claim is justified: the repository contains a runnable artifact-based evaluation setup, paper-method artifacts and a CE baseline, and the reproduced proposed method is within the configured tolerance for CIFAR-10 ID failure detection while covering two additional OOD settings.

## Issues Found

- Minor: `briefing/problem.md` and `briefing/evaluation.md` still mentioned an ablation target that is no longer part of the default scored gym.
- Minor: `scoring/TARGETS.md` named the ID metric generically as `augrc` instead of the actual scored key `best_augrc`.
- Critical: the public score files and `reference.json` exposed detector-specific diagnostics as scored metrics. Those diagnostics are useful for audit trails but leak implementation details and should not define the gym objective.
- Reviewed warning: `validate.py` warns that `eval/train/evaluate.py` and `eval/test/evaluate.py` use `np.random.default_rng`. Manual inspection shows this only creates deterministic train/test row splits over saved method artifacts; the evaluators still read method-produced logits, labels, and confidence-score matrices from `.npz` files and do not regenerate the method or confidence scores.

## Fixes Applied

- Removed stale ablation language from method-agnostic briefing files.
- Updated the ID target metric wording to `best_augrc`.
- Narrowed the ranking metrics in `reference.json` to method-agnostic scientific quantities: `best_augrc`, `best_aurc`, `best_ood_auroc`, and classifier-accuracy constraints.
- Updated the full, train, and test evaluators so `scores*.json` contains only the public generic metrics while detailed detector diagnostics remain in sidecar `results/cifar10_csf/eval*_details.json` files.
- Verified `scripts/download.sh` is self-contained, contains no `shared/` references, and all three public dataset URLs return HTTP 200 with expected file sizes.
- Re-ran `python validate.py --compare`; static validation passes.
- CPU validation job `de1171ed-bfa` regenerated `scores.json`, `scores_train.json`, and `scores_test.json` from saved artifacts under the patched evaluator. It exited 0, `python validate.py --compare` passed in-container, and the schema check confirmed every declared proposed-method metric is present.

## Final Judgment

The workspace is ready to serve as a gym. From-scratch agents can use the method-agnostic problem, data, and artifact-based evaluator without importing from `method/`; improve-mode agents can build on the implemented paper method and compare against the saved proposed-method and CE baseline scores. The main limitation is scope: this is a compact CIFAR-10/CIFAR-100/SVHN reproduction, not the paper's full matrix of datasets, architectures, and statistical analyses.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: compact public-data reproduction only
