# Paper's Method

## Key Contribution

The paper is a systematic benchmark and analysis of confidence scoring functions for failure and OOD detection under representation and training changes. Its core contribution is not a single new detector, but a controlled comparison that connects detector performance to learned representation geometry, OOD proximity, training paradigm, and projection-based feature filtering.

## Approach

The paper evaluates many confidence scoring functions on classifiers trained or fine-tuned for CIFAR-10, CIFAR-100, SuperCIFAR-100, and TinyImageNet. It groups OOD datasets into near, mid, and far regimes using CLIP embedding distances, then measures selective-classification quality using AURC and AUGRC.

The benchmark includes probability and logit scores, feature-geometry scores, gradient-based scores, reconstruction-error scores, Monte-Carlo Dropout variants, and confidence-specific training paradigms such as ConfidNet, DeVries-style confidence learning, and Deep Gamblers. It also studies a projection filtering procedure: fit PCA subspaces on penultimate features, reconstruct features through global or class-conditioned subspaces, and evaluate how confidence scores change after filtering.

For statistical comparison, the paper ranks methods across paired experimental blocks, applies a Friedman test, uses Conover posthoc tests with Holm correction, and summarizes indistinguishable top groups as Bron-Kerbosch cliques.

## Main Claims

The primary claim is that OOD confidence-score performance depends strongly on the learned representation and shift regime, so no single score dominates universally.

Main reported findings include:

- Probabilistic confidence scores such as MSR and GEN are strongest for in-distribution misclassification detection.
- For CNNs trained from scratch, logit and geometry-aware scores are competitive on OOD detection; Energy and MLS are strong on CIFAR-10 near-OOD, while NNGuide, CTM-family scores, and fDBD become important under stronger shifts or different class geometry.
- For fine-tuned ViTs, GradNorm and KPCA reconstruction error remain consistently competitive across near, mid, and far OOD regimes.
- Monte-Carlo Dropout has a class-count-dependent tradeoff: it is less helpful on simple low-class-count settings such as CIFAR-10 but becomes more useful as the label space grows.
- PCA projection filtering can improve selected detectors by removing representation directions that do not support class-consistent structure, with the useful projection depending on backbone and shift regime.

## Reproduction in This Gym (the reference, `cnn_csf_reproduction`)

- **Backbone and paradigm:** VGG-13 (with dropout) trained from scratch on the 45k CIFAR-10 training split with the Deep Gamblers paradigm (an 11th abstention output, loss −log(o·p_y + p_abstain) after 100 epochs of cross-entropy pre-training), FD-Shifts CIFAR-10 recipe: SGD lr 0.1, momentum 0.9, weight decay 5e-4, batch 128, cosine schedule over 300 epochs, random crop + flip + Cutout(16). The reward o is selected on the validation split by ID AUGRC from {2.2, 3, 6, 10} (selected: 10). Three seeds (0, 1, 2).
- **Confidence scoring functions** (`method/csf_scores.py`), all fitted on training features with temperature scaling tuned on validation: MSR, MLS, Energy, GEN, predictive entropy, PCE, Rényi and guessing entropy, GradNorm, CTM, CTMmean, Mahalanobis, fDBD, NNGuide, PCA reconstruction error, ViM and its residual, NeCo, and the Deep Gamblers reservation/margin scores; plus the logit/feature scores recomputed after global and class-predicted PCA projection filtering (Sec. 3.2).
- **Selection:** the evaluator reports the best submitted score per metric by its 3-run mean, as the paper's Table 2 reports the best score per setting. On the hidden test the reference's winners follow the paper's pattern: a probabilistic score (PCE) for ID failures, GEN for near-OOD, and projection-filtered NNGuide for mid-OOD.
- **Not reproduced:** ConfidNet and DeVries paradigms, Monte-Carlo Dropout, the ViT backbone, the other ID datasets, TinyImageNet / iSUN / LSUN / far-OOD sets, and the Friedman/Conover/clique statistics.
- **Baseline (`vgg13_ce_baseline`):** the same VGG-13 and recipe trained with plain cross-entropy, scored with MSR only.
