# Evaluation

## Metrics

The primary metric is Area Under the Generalized Risk-Coverage Curve (AUGRC), where lower is better. A confidence score orders examples from most acceptable to least acceptable; sweeping an acceptance threshold gives risk at each coverage level, and AUGRC summarizes the total failure risk over that sweep.

AURC may be reported as a secondary metric for compatibility with earlier selective-classification work, also with lower being better. For compact scoring, AUGRC is the metric that determines the target score.

## Baselines and Targets

Reference targets use the paper's CIFAR-10 non-MCD AUGRC results from Table 2 where the compact benchmark has the matching condition:

- ID failure detection on the CIFAR-10 test set: 3.9132 AUGRC.
- Near-OOD with CIFAR-100 and TinyImageNet: 163.4954 and 149.7686 AUGRC, respectively.
- Mid-OOD with iSUN, LSUN cropped, LSUN resized, and SVHN: 133.5868, 148.6756, 148.4497, and 287.3275 AUGRC, respectively.

The ablation target is qualitative in the compact benchmark. The paper's clique/rank analysis reports that the designated variant can improve selected confidence scores in the mid-OOD setting. The reproduction should report both sides of the ablation rather than only the better one.

## Evaluation Protocol

Train or load a CIFAR-10 classifier using the benchmark's fixed training and validation split. Select any confidence-score hyperparameters using only training/validation data. Evaluate ID failure detection on the CIFAR-10 test set by ranking correct versus incorrect CIFAR-10 predictions.

For OOD evaluation, compare OOD examples against only correctly classified CIFAR-10 test examples. CIFAR-10 misclassifications are discarded for this OOD ranking because they are handled by the separate ID failure-detection experiment. Use the paper's CIFAR-10 OOD grouping where possible. This compact gym uses CIFAR-100 for near-OOD and SVHN for mid-OOD because both are public, small enough for a smoke reproduction, and included in the paper's CIFAR-10 OOD suite. Report per-dataset AUGRC and any aggregate as a transparent average over the listed datasets.

Do not tune thresholds or hyperparameters on the OOD test sets. If multiple random seeds are used, report the mean and keep the same seeds across compared methods.
