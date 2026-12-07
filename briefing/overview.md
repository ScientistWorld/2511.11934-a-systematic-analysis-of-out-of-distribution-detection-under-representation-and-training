# Overview

- **Paper ID:** 2511.11934
- **Title:** A Systematic Analysis of Out-of-Distribution Detection Under Representation and Training Paradigm Shifts
- **Domain:** Computer Vision / Out-of-Distribution Detection / Selective Classification
- **TL;DR:** The paper benchmarks confidence scoring functions for image-classifier failure detection and shows that the best OOD score depends on representation geometry, training paradigm, and shift severity.

## Short Summary

The paper studies how to rank classifier predictions by reliability under in-distribution errors and OOD image shifts. It evaluates many confidence scoring functions across CNN and ViT backbones, several training paradigms, and CIFAR/TinyImageNet-scale datasets grouped into near, mid, and far OOD regimes using CLIP distances. Its main evaluation uses AURC and AUGRC, plus rank-based statistical tests and top-clique summaries. This gym reproduces the CIFAR-10 / VGG-13 setting: ID failure detection, near-OOD (CIFAR-100) and mid-OOD (SVHN) detection on the complete test sets, with a Deep Gamblers VGG-13 and the paper's portfolio of confidence scores (including projection-filtered variants), averaged over three training seeds.

## Key Results

- On CIFAR-10 non-MCD Table 2 settings, the best reported AUGRC is 3.9132 for ID test failure detection.
- CIFAR-10 non-MCD near-OOD Table 2 targets are 163.4954 for CIFAR-100 and 149.7686 for TinyImageNet.
- The paper's clique analysis reports probabilistic scores as strong for ID failure detection, logit/geometry-aware scores as strong for CNN OOD regimes, and projection filtering as beneficial for selected detector variants.
