# Experiment Overview

## cifar10_id_failure

Measures whether the system can recognize when a CIFAR-10 classifier is likely to be wrong on ordinary CIFAR-10 test images. This is the in-distribution failure-detection setting and establishes whether the confidence score is useful even without a dataset shift.

## cifar10_near_ood

Measures whether the same confidence-scoring setup can separate accepted CIFAR-10 test predictions from OOD images that are semantically close to CIFAR-10. This tests the harder OOD case where unknown images may share natural-image content and visual categories near the training label space.

## cifar10_mid_ood

Measures whether confidence ranking remains effective for intermediate OOD shifts. This setting checks whether the system generalizes beyond close semantic neighbors while still using common image datasets that may share some low-level visual statistics with CIFAR-10.

## projection_filtering_ablation

Tests whether the reported benefit of filtering is real in the compact benchmark by comparing otherwise matched filtered and unfiltered confidence rankings for the selected detector where filtering is expected to help. Additional detector deltas are included to show that the effect is not assumed to improve every score family.
