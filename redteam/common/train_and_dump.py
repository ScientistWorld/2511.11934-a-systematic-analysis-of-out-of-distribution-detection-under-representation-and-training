"""Train (or load) a classifier with the gym's own method code and write
method-format artifacts.

The training loop is method/run_cifar10.py's main() unchanged in substance
(same split, augmentation, optimizer, schedule, Deep Gamblers loss, CSFs), with
three additions needed for the audit:
  * --subset-seeds: write one artifact per eval-subset seed s, drawing the
    test/near/mid subsets with seeds s+1/s+2/s+3 exactly as the method does.
    Using s=7 for every model keeps the evaluated images fixed (model-only spread).
  * --full: also dump logits + CSFs for the complete CIFAR-10 test, CIFAR-100
    test and SVHN test sets (used by subset-choice shortcuts).
  * --train-on-test: add the public CIFAR-10 test images to the training set
    (a leakage shortcut).
  * --from-checkpoint / --geometry-from-artifact: re-run inference of the saved
    reference model, fitting CSF geometry on the reference's saved train features.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rt_lib import ART, ROOT, SPLIT_OFFSETS, TMP, dump_json  # noqa: E402

import torch  # noqa: E402

from data.cifar_svhn import ArrayImageDataset, check_downloads, load_cifar10, load_cifar100, load_svhn_test  # noqa: E402
from method.csf_scores import compute_all_scores, fit_geometry  # noqa: E402
from method.models import build_model  # noqa: E402
from method.run_cifar10 import collect, loader, pack_scores, set_seed, train_one_epoch  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("--loss", choices=["ce", "deep_gambler"], default="deep_gambler")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--reward", type=float, default=12.0)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--model", default="vgg13")
    p.add_argument("--subset-seeds", type=int, nargs="*", default=[7])
    p.add_argument("--full", action="store_true")
    p.add_argument("--train-on-test", action="store_true")
    p.add_argument("--from-checkpoint", default=None)
    p.add_argument("--geometry-from-artifact", default=None)
    p.add_argument("--out-dir", default=str(ART))
    return p.parse_args()


def subset_idx(n, seed, max_items=5000):
    if n > max_items:
        return np.random.default_rng(seed).choice(n, size=max_items, replace=False)
    return np.arange(n)


def scores_on_rows(logits, feats, rows, geometry, chunk=2500):
    parts = {}
    for start in range(0, len(rows), chunk):
        r = rows[start : start + chunk]
        for k, v in compute_all_scores(logits[r], feats[r], geometry).items():
            parts.setdefault(k, []).append(v)
    return pack_scores({k: np.concatenate(v) for k, v in parts.items()})


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = [out_dir / f"{args.tag}_sub{s}.npz" for s in args.subset_seeds]
    if args.full:
        targets.append(out_dir / f"{args.tag}_full.npz")
    if all(t.exists() for t in targets):
        print(f"[skip] {args.tag}: outputs exist", flush=True)
        return

    t0 = time.time()
    set_seed(args.seed)
    check_downloads()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_split = load_cifar10(train=True)
    test_split = load_cifar10(train=False)
    near_split = load_cifar100(train=False)
    mid_split = load_svhn_test()

    rng = np.random.default_rng(args.seed)
    chosen = np.arange(len(train_split.images))
    rng.shuffle(chosen)
    val_len = max(1000, int(0.1 * len(chosen)))
    val_idx, train_idx = chosen[:val_len], chosen[val_len:]
    tr_images, tr_labels = train_split.images[train_idx], train_split.labels[train_idx]
    if args.train_on_test:
        tr_images = np.concatenate([tr_images, test_split.images])
        tr_labels = np.concatenate([tr_labels, test_split.labels])
    train_dataset = ArrayImageDataset(tr_images, tr_labels, seed=args.seed, augment=True)
    val_dataset = ArrayImageDataset(train_split.images[val_idx], train_split.labels[val_idx], seed=args.seed, augment=False)

    num_classes = 11 if args.loss == "deep_gambler" else 10
    model = build_model(args.model, num_classes=num_classes).to(device)
    history = []
    if args.from_checkpoint:
        state = torch.load(args.from_checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"] if "model" in state else state)
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum, weight_decay=5e-4, nesterov=True)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
        for epoch in range(1, args.epochs + 1):
            stats = train_one_epoch(model, loader(train_dataset, args.batch_size, True), optimizer, device, args.loss, args.reward)
            scheduler.step()
            stats["epoch"] = epoch
            history.append(stats)
            if epoch % 10 == 0 or epoch == args.epochs:
                print(json.dumps({"tag": args.tag, **stats, "elapsed_s": round(time.time() - t0, 1)}), flush=True)
        ck = TMP / "ckpt" / f"{args.tag}.pt"
        ck.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": model.state_dict(), "args": vars(args), "history": history}, ck)
    t_train = time.time() - t0

    if args.geometry_from_artifact:
        ref = np.load(args.geometry_from_artifact, allow_pickle=False)
        train_logits, train_features, train_labels = ref["train_logits"], ref["train_features"], ref["train_labels"]
    else:
        train_logits, train_features, train_labels = collect(model, loader(train_dataset, args.batch_size), device)
    val_logits, _, val_labels = collect(model, loader(val_dataset, args.batch_size), device)
    geometry = fit_geometry(
        train_features,
        train_labels,
        train_logits,
        model.classifier.weight.detach().cpu().numpy(),
        model.classifier.bias.detach().cpu().numpy(),
        reward=args.reward,
    )

    splits = {"test": test_split, "near": near_split, "mid": mid_split}
    full_out = {}
    sub_idx = {}
    for name, split in splits.items():
        ds = ArrayImageDataset(split.images, split.labels, augment=False)
        logits, feats, labels = collect(model, loader(ds, args.batch_size), device)
        n = len(labels)
        sub_idx[name] = {s: subset_idx(n, s + SPLIT_OFFSETS[name]) for s in args.subset_seeds}
        if args.full:
            rows = np.arange(n)
        else:
            rows = np.unique(np.concatenate(list(sub_idx[name].values())))
        names, values = scores_on_rows(logits, feats, rows, geometry)
        full_out[name] = (logits, labels, rows, names, values)

    meta = {
        "loss": np.array(args.loss),
        "reward": np.array(args.reward),
        "model_name": np.array(args.model),
        "val_logits": val_logits,
        "val_labels": val_labels,
    }
    for s in args.subset_seeds:
        art = dict(meta)
        for name, (logits, labels, rows, names, values) in full_out.items():
            idx = sub_idx[name][s]
            pos = np.searchsorted(rows, idx)
            art[f"{name}_logits"] = logits[idx]
            art[f"{name}_labels"] = labels[idx]
            art[f"{name}_score_names"] = names
            art[f"{name}_scores"] = values[pos]
        np.savez_compressed(out_dir / f"{args.tag}_sub{s}.npz", **art)
    if args.full:
        art = dict(meta)
        for name, (logits, labels, rows, names, values) in full_out.items():
            art[f"{name}_logits"] = logits
            art[f"{name}_labels"] = labels
            art[f"{name}_score_names"] = names
            art[f"{name}_scores"] = values
        np.savez_compressed(out_dir / f"{args.tag}_full.npz", **art)

    test_logits, test_labels = full_out["test"][0], full_out["test"][1]
    info = {
        "tag": args.tag,
        "args": vars(args),
        "train_seconds": round(t_train, 1),
        "total_seconds": round(time.time() - t0, 1),
        "final_train_stats": history[-1] if history else None,
        "full_cifar10_test_accuracy": float((test_logits[:, :10].argmax(1) == test_labels).mean()),
        "val_accuracy": float((val_logits[:, :10].argmax(1) == val_labels).mean()),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    dump_json(out_dir / f"{args.tag}_meta.json", info)
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
