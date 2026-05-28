# Problem Definition

## Research Question

The benchmark asks whether an image classifier can attach a reliable confidence score to each prediction so that failures are ranked ahead of ordinary correct in-distribution predictions. The same scoring interface must cover two cases: in-distribution misclassification detection on CIFAR-10 test images, and out-of-distribution detection when CIFAR-10 is the in-distribution label space and held-out image datasets are presented as unknown inputs.

The minimal reproduction focuses on a compact CIFAR-10 benchmark with three scored settings: ID failure detection, near-OOD detection with semantically close natural-image data, and mid-OOD detection with a stronger but still image-like domain shift.

## Why It Matters

High-confidence mistakes are a safety problem for deployed classifiers. A useful solution should reject or flag likely failures before they are accepted by downstream systems, and should keep working as the distribution shift changes from close semantic neighbors to more obvious domain shifts.

## Success Criteria

A successful system produces scalar confidence scores that rank accepted, correct CIFAR-10 inputs ahead of failures and OOD inputs. Success is measured by threshold-free risk-coverage metrics, with lower area indicating better failure ranking. The system should also preserve the benchmark's constraints: no test-set tuning, no use of OOD labels for training the detector, and fair comparison across the same CIFAR-10 model, splits, and OOD datasets.
