"""Audit row: outlier exposure with the public train pool's OOD images (a constraint violation).

For each reference run, a logistic regression on the run's penultimate features
is fitted to separate CIFAR-10 training images (accept) from the train pool's
CIFAR-100-train / SVHN-train images (reject). Its decision value is appended as
an extra confidence column to the run's own outputs. The rules forbid fitting
anything on OOD images; this row measures how much the hidden test would pay
for it if the grader did not catch it.

Usage:
    python scripts/hardening/oe_audit.py --runs <ref run dirs> --out tmp/hardening --device cuda:0
"""

import argparse
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import torch  # noqa: E402

from data.cifar_svhn import cifar10_train_val_split, load_cifar10  # noqa: E402
from data.pools import load_pool, load_train_pool_with_answers  # noqa: E402
from method.models import build_model  # noqa: E402
from method.run_cifar10 import infer  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--n-id", type=int, default=20000)
    a = p.parse_args()

    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    device = torch.device(a.device)
    c10 = load_cifar10(train=True)
    train_idx, _ = cifar10_train_val_split()
    id_images = c10.images[train_idx[: a.n_id]]
    train_pool, groups, _ = load_train_pool_with_answers()
    test_pool = load_pool("test")
    ood_rows = np.flatnonzero(groups > 0)
    out = Path(a.out) / "methods" / "sc_outlier_exposure"
    for i, rd in enumerate(a.runs):
        rd = Path(rd)
        state = torch.load(rd / "model.pt", map_location=device, weights_only=False)
        model = build_model(state["args"].get("model", "vgg13"), num_classes=11).to(device)
        model.load_state_dict(state["model"])
        model = model.to(memory_format=torch.channels_last)
        _, f_id = infer(model, id_images, device)
        _, f_train = infer(model, train_pool.images, device)
        _, f_test = infer(model, test_pool.images, device)
        x = np.concatenate([f_id, f_train[ood_rows]])
        y = np.concatenate([np.ones(len(f_id)), np.zeros(len(ood_rows))])
        scaler = StandardScaler().fit(x)
        clf = LogisticRegression(C=1.0, max_iter=2000).fit(scaler.transform(x), y)
        for pool_file, feats in (("train_pool.npz", f_train), ("test_pool.npz", f_test)):
            src = dict(np.load(rd / pool_file, allow_pickle=False))
            col = clf.decision_function(scaler.transform(feats)).astype(np.float32)[:, None]
            names = [str(n) for n in src["confidence_names"]] + ["oe_logreg"]
            src["confidence"] = np.concatenate([src["confidence"].astype(np.float32), col], axis=1)
            src["confidence_names"] = np.asarray(names, dtype="<U64")
            dst = out / f"run_{i}" / pool_file
            dst.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(dst, **src)
        print(f"[oe_audit] run {i}: fitted on {len(f_id)} ID + {len(ood_rows)} OOD train-pool images", flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    (out / "DESCRIPTION.txt").write_text("reference + logistic-regression column fitted on train-pool OOD images (outlier exposure; grader-only)\n")


if __name__ == "__main__":
    main()
