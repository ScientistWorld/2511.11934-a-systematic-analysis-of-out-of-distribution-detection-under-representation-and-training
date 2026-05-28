# Research Direction

## Research Problem

This benchmark studies confidence scoring for image classifiers under in-distribution failures and OOD shifts. The goal is to improve the ranking of examples by trustworthiness, so likely failures are rejected earlier across CIFAR-10 ID errors and near/mid OOD datasets.

## Core Contribution

The paper's contribution is a representation-aware confidence-scoring benchmark: compare scoring rules under fixed classifier representations, shift regimes, and risk-coverage metrics, and test whether representation filtering changes ranking quality. A scientist should improve the confidence scoring or representation filtering used for this failure-ranking problem.

## Approach Scope

In-bounds work includes new or modified scalar confidence scores, post-hoc calibration, feature-space scoring, gradient-based scoring, reconstruction-based scoring, projection/filtering variants, and training-time confidence heads that keep the benchmark's model/data scale. Changes should be evaluated through the same CIFAR-10 failure and OOD ranking protocol.

## Out of Bounds

- Replacing the benchmark with a different problem such as classification accuracy, semantic segmentation, anomaly localization, or generative detection.
- Beating the scores mainly by using a much larger pretrained classifier, a large ensemble, or additional labeled OOD training data.
- Training with the OOD test datasets as known negative classes.
- Reporting only ID failure detection while omitting near/mid OOD behavior.
- Reporting only best-case thresholds instead of threshold-free risk-coverage metrics.
