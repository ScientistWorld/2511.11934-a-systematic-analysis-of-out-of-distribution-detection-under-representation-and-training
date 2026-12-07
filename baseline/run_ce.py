"""Cross-entropy baseline: VGG-13 without the abstention output, MSR confidence only.

Same data split, architecture, optimizer, schedule, augmentation (the FD-Shifts
CIFAR-10 recipe) and seeds as the reference; only the training loss (plain
cross-entropy, no abstention output) and the scoring (maximum softmax response,
Hendrycks & Gimpel 2016) differ.
"""

import argparse

from method.pipeline import main as pipeline_main


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--name", default="vgg13_ce_baseline")
    p.add_argument("--device", default=None)
    a = p.parse_args()
    argv = ["--name", a.name, "--recipe", f"fds_ce_e{a.epochs}", "--loss", "ce", "--seeds", *map(str, a.seeds),
            "--epochs", str(a.epochs), "--keep", "msr"]
    if a.device:
        argv += ["--device", a.device]
    pipeline_main(argv)


if __name__ == "__main__":
    main()
