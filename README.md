# A Systematic Analysis of Out-of-Distribution Detection Under Representation and Training Paradigm Shifts

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2511.11934"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2511.11934-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2511.11934](https://arxiv.org/abs/2511.11934) |
|:---|:---|
| **Domain** | Computer Vision / Out-of-Distribution Detection / Selective Classification |
| **TL;DR** | The paper benchmarks confidence scoring functions for image-classifier failure detection and shows that the best OOD score depends on representation geometry, training paradigm, and shift severity. |

## Summary

The paper studies how to rank classifier predictions by reliability under in-distribution errors and OOD image shifts. It evaluates many confidence scoring functions across CNN and ViT backbones, several training paradigms, and CIFAR/TinyImageNet-scale datasets grouped into near, mid, and far OOD regimes using CLIP distances. Its main evaluation uses AURC and AUGRC, plus rank-based statistical tests and top-clique summaries. A compact reproduction can focus on CIFAR-10 ID failure detection, CIFAR-10 near- and mid-OOD detection, and an ablation of projection filtering.

## Problem

The benchmark asks whether an image classifier can attach a reliable confidence score to each prediction so that failures are ranked ahead of ordinary correct in-distribution predictions. The same scoring interface must cover two cases: in-distribution misclassification detection on CIFAR-10 test images, and out-of-distribution detection when CIFAR-10 is the in-distribution label space and held-out image datasets are presented as unknown inputs.

The minimal reproduction focuses on a compact CIFAR-10 benchmark with three scored settings: ID failure detection, near-OOD detection with semantically close natural-image data, and mid-OOD detection with a stronger but still image-like domain shift.

## The paper's method

The paper is a systematic benchmark and analysis of confidence scoring functions for failure and OOD detection under representation and training changes. Its core contribution is not a single new detector, but a controlled comparison that connects detector performance to learned representation geometry, OOD proximity, training paradigm, and projection-based feature filtering.

## Key results of the paper

- On CIFAR-10 non-MCD Table 2 settings, the best reported AUGRC is 3.9132 for ID test failure detection.
- CIFAR-10 non-MCD near-OOD Table 2 targets are 163.4954 for CIFAR-100 and 149.7686 for TinyImageNet.
- The paper's clique analysis reports probabilistic scores as strong for ID failure detection, logit/geometry-aware scores as strong for CNN OOD regimes, and projection filtering as beneficial for selected detector variants.

## Run it

```bash
pip install sciworld
sw research 2511.11934 --mode innovate --agent claude-code
sw evaluate 2511.11934
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

