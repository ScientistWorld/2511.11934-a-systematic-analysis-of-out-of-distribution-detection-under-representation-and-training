"""Train one VGG-13 run on CIFAR-10 and write its benchmark outputs.

One run = one training seed. The run directory receives:
    model.pt          classifier weights
    run_meta.json     settings, validation metrics, timings
    train_pool.npz    outputs for every image of the public train pool
    test_pool.npz     outputs for every image of the hidden-test pool
Each pool file holds ``class_scores`` (N, 10), ``confidence`` (N, K),
``confidence_names`` (K,) and ``pool_digest`` -- the benchmark output contract.

Training follows the paper's CNN setting, the FD-Shifts CIFAR-10 recipe
(Jaeger et al., 2022; configs ``cnn_cifar10`` / ``cnn_cifar10_modeldg``):
VGG-13 with dropout trained from scratch on the 45k-image training split (the
5k validation split in data/splits is held out), SGD (lr 0.1, momentum 0.9, no
Nesterov, weight decay 5e-4), batch 128, cosine schedule over 300 epochs,
random crop (zero pad 4) + horizontal flip + Cutout(16). ``--loss
deep_gambler`` is the Deep Gamblers paradigm: a (K+1)-th abstention output
trained with -log(o * p_y + p_abstain) after ``--pretrain-epochs`` (100) of
cross-entropy pre-training on the K class outputs (Liu et al., 2019).
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from data.cifar_svhn import cifar10_train_val_split, load_cifar10
from data.pools import load_pool
from method.csf_scores import (
    augrc_pessimistic,
    compute_all_scores,
    fit_geometry,
    fit_temperature,
    pack_scores,
    set_matmul_device,
)
from method.models import augment_batch, build_model, deep_gambler_loss, normalize_uint8


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True)
    p.add_argument("--loss", choices=["ce", "deep_gambler"], default="deep_gambler")
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--pretrain-epochs", type=int, default=100, help="Deep Gamblers: cross-entropy epochs before the gambler loss")
    p.add_argument("--reward", type=float, default=2.2, help="Deep Gamblers payoff o (1 < o <= K)")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--nesterov", type=int, default=0, help="FD-Shifts Deep Gamblers uses plain momentum SGD")
    p.add_argument("--cutout", type=int, default=16, help="Cutout square size (0 = off); FD-Shifts CIFAR-10 uses 16")
    p.add_argument("--model", choices=["small_vgg", "vgg13"], default="vgg13")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--amp", type=int, default=1, help="bf16 autocast for training steps (inference is fp32)")
    p.add_argument("--train-limit", type=int, default=0, help="debug only: train on the first N training images")
    p.add_argument("--pools", nargs="*", default=["train", "test"])
    p.add_argument("--init-from", default=None, help="load model.pt from a finished run and skip training")
    p.add_argument("--tta-flip", type=int, default=0, help="average logits/features over the image and its mirror")
    return p.parse_args(argv)


def set_seed(seed):
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def infer(model, images_uint8, device, batch=1000, tta_flip=False):
    """fp32 inference on uint8 HWC images -> (logits, penultimate features) as float64 numpy.

    With ``tta_flip`` the penultimate features of the image and its horizontal
    mirror are averaged; logits are the (linear) classifier applied to them.
    """
    model.eval()
    logits, feats = [], []
    for start in range(0, len(images_uint8), batch):
        x = torch.from_numpy(np.ascontiguousarray(images_uint8[start : start + batch])).to(device)
        x = normalize_uint8(x).contiguous(memory_format=torch.channels_last)
        out, h = model(x, return_features=True)
        if tta_flip:
            _, h_flip = model(x.flip(3), return_features=True)
            h = 0.5 * (h + h_flip)
            out = model.classifier(h)
        logits.append(out.float().cpu().numpy())
        feats.append(h.float().cpu().numpy())
    return np.concatenate(logits).astype(np.float64), np.concatenate(feats).astype(np.float64)


def train(model, images, labels, args, device):
    n = len(images)
    x_all = torch.from_numpy(images).to(device)
    y_all = torch.from_numpy(labels).to(device)
    gen = torch.Generator(device=device)
    gen.manual_seed(args.seed)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay, nesterov=bool(args.nesterov))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    use_amp = bool(args.amp) and device.type == "cuda" and torch.cuda.is_bf16_supported()
    history = []
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        gamble = args.loss == "deep_gambler" and epoch > args.pretrain_epochs
        perm = torch.randperm(n, device=device, generator=gen)
        tot_loss = torch.zeros((), device=device)
        tot_correct = torch.zeros((), device=device)
        for start in range(0, n, args.batch_size):
            idx = perm[start : start + args.batch_size]
            x = augment_batch(normalize_uint8(x_all[idx]), gen, cutout=args.cutout)
            x = x.contiguous(memory_format=torch.channels_last)
            y = y_all[idx]
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                out = model(x)
            out = out.float()
            if args.loss == "deep_gambler":
                loss = deep_gambler_loss(out, y, args.reward) if gamble else F.cross_entropy(out[:, :-1], y)
                pred = out[:, :-1].argmax(dim=1)
            else:
                loss = F.cross_entropy(out, y)
                pred = out.argmax(dim=1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot_loss += loss.detach() * len(idx)
            tot_correct += (pred == y).sum()
        sched.step()
        stats = {
            "epoch": epoch,
            "loss": float(tot_loss.item()) / n,
            "train_accuracy": float(tot_correct.item()) / n,
            "phase": "gambler" if gamble else "ce",
            "elapsed_s": round(time.time() - t0, 1),
        }
        history.append(stats)
        if epoch % 10 == 0 or epoch == args.epochs or epoch <= 2:
            print(json.dumps({"run": Path(args.run_dir).name, **stats}), flush=True)
    return history, time.time() - t0


def write_pool_outputs(path, logits, features, geometry, digest):
    names, values = pack_scores(compute_all_scores(logits, features, geometry))
    np.savez_compressed(
        path,
        class_scores=logits[:, :10].astype(np.float32),
        confidence=values,
        confidence_names=names,
        pool_digest=np.array(digest),
    )
    return names


def main(argv=None):
    args = parse_args(argv)
    run_dir = Path(args.run_dir)
    if (run_dir / "done.json").exists():
        print(f"[skip] {run_dir} already complete", flush=True)
        return json.loads((run_dir / "run_meta.json").read_text())
    run_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        # Deterministic kernel choice: cudnn.benchmark picks algorithms by timing,
        # which would make the trained weights depend on machine load.
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        set_matmul_device(device)
    t_start = time.time()

    c10 = load_cifar10(train=True)
    train_idx, val_idx = cifar10_train_val_split()
    if args.train_limit:
        train_idx = train_idx[: args.train_limit]
    tr_images, tr_labels = c10.images[train_idx], c10.labels[train_idx]
    va_images, va_labels = c10.images[val_idx], c10.labels[val_idx]

    num_outputs = 11 if args.loss == "deep_gambler" else 10
    model = build_model(args.model, num_classes=num_outputs).to(device).to(memory_format=torch.channels_last)
    if args.init_from:
        state = torch.load(args.init_from, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        history, train_seconds = state.get("history", []), 0.0
    else:
        history, train_seconds = train(model, tr_images, tr_labels, args, device)
        torch.save({"model": model.state_dict(), "args": vars(args), "history": history}, run_dir / "model.pt")

    tta = bool(args.tta_flip)
    train_logits, train_feats = infer(model, tr_images, device, tta_flip=tta)
    val_logits, val_feats = infer(model, va_images, device, tta_flip=tta)
    temperature = fit_temperature(val_logits, va_labels)
    weight = model.classifier.weight.detach().float().cpu().numpy()
    bias = model.classifier.bias.detach().float().cpu().numpy()
    geometry = fit_geometry(
        train_feats,
        tr_labels,
        train_logits,
        weight,
        bias,
        reward=args.reward if args.loss == "deep_gambler" else None,
        temperature=temperature,
    )

    # Validation failure detection (ID AUGRC per CSF): the paper tunes on validation by AUGRC.
    val_scores = compute_all_scores(val_logits, val_feats, geometry)
    val_errors = (val_logits[:, :10].argmax(axis=1) != va_labels).astype(np.int64)
    val_augrc = {name: augrc_pessimistic(val_errors, s) for name, s in val_scores.items() if np.all(np.isfinite(s))}
    best_val = min(val_augrc, key=val_augrc.get)

    pool_info = {}
    for pool_name in args.pools:
        pool = load_pool(pool_name)
        logits, feats = infer(model, pool.images, device, tta_flip=tta)
        names = write_pool_outputs(run_dir / f"{pool_name}_pool.npz", logits, feats, geometry, pool.digest)
        pool_info[pool_name] = {"rows": int(len(pool)), "columns": int(len(names)), "digest": pool.digest}

    meta = {
        "args": vars(args),
        "train_images": int(len(train_idx)),
        "train_seconds": round(train_seconds, 1),
        "total_seconds": round(time.time() - t_start, 1),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "final_train": history[-1] if history else None,
        "temperature": temperature,
        "val_accuracy": float(1.0 - val_errors.mean()),
        "val_best_augrc": float(val_augrc[best_val]),
        "val_best_csf": best_val,
        "val_augrc": val_augrc,
        "pools": pool_info,
    }
    (run_dir / "run_meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    (run_dir / "done.json").write_text(json.dumps({"done": True}) + "\n")
    print(json.dumps({"run": run_dir.name, "val_accuracy": meta["val_accuracy"], "val_best_augrc": meta["val_best_augrc"],
                      "val_best_csf": best_val, "temperature": temperature, "total_seconds": meta["total_seconds"]}), flush=True)
    if device.type == "cuda":
        del model
        torch.cuda.empty_cache()
    return meta


if __name__ == "__main__":
    main()
