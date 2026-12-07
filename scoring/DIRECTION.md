# Research Direction

## Research Problem

Rank a CIFAR-10 classifier's predictions by trustworthiness so that likely failures — ordinary misclassifications, semantically close unknown images (CIFAR-100), and images under a stronger domain shift (SVHN) — are rejected before correct predictions. One scoring approach has to work across all three failure sources.

## Core Contribution

The paper is a representation-aware benchmark of confidence scoring under controlled representations: which scoring rules work depends on the learned feature geometry, the training paradigm and the severity of the shift, and simple feature-space filtering can change which scores win. A scientist should improve the confidence ranking across the three regimes at the benchmark's model and data scale, without giving up classification accuracy.

## Approach Scope

In bounds: new or modified confidence scores (probability, logit, feature-geometry, gradient, reconstruction based), post-hoc calibration fitted on the validation split, feature filtering / projection, combinations of scores selected on ID validation data, training paradigms that change how the same-scale network is trained on CIFAR-10 (confidence heads, abstention outputs, regularisers, augmentation, schedule), and test-time augmentation of the same network.

## Out of Bounds

- Training, fitting or tuning anything on CIFAR-100 or SVHN images (outlier exposure with the evaluation datasets), or using any other external data.
- Pretrained or substantially larger networks, or ensembles of several networks inside one run.
- Reading the raw test files, matching test images against them, or using CIFAR-10 test labels.
- Submitting copies of one run, or choosing seeds by test results.
- Changing the problem (different ID dataset, different metric, thresholded instead of threshold-free scoring).
