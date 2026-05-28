import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from data.cifar_svhn import ArrayImageDataset, check_downloads, load_cifar10, load_cifar100, load_svhn_test
from method.csf_scores import compute_all_scores, fit_geometry
from method.models import build_model, deep_gambler_loss


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = REPO_ROOT / "results" / "cifar10_csf" / "artifacts.npz"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--optimizer", choices=["sgd", "adamw"], default="sgd")
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--train-items", type=int, default=50000)
    parser.add_argument("--eval-items", type=int, default=5000)
    parser.add_argument("--loss", choices=["ce", "deep_gambler"], default="deep_gambler")
    parser.add_argument("--reward", type=float, default=12.0)
    parser.add_argument("--model", choices=["small_vgg", "vgg13"], default="vgg13")
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def loader(dataset, batch_size, shuffle=False):
    workers = 2 if torch.cuda.is_available() else 0
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=workers, pin_memory=torch.cuda.is_available())


@torch.no_grad()
def collect(model, data_loader, device):
    model.eval()
    all_logits, all_features, all_labels = [], [], []
    for x, y in data_loader:
        x = x.to(device)
        logits, features = model(x, return_features=True)
        all_logits.append(logits.detach().cpu().numpy())
        all_features.append(features.detach().cpu().numpy())
        all_labels.append(y.numpy())
    return np.concatenate(all_logits), np.concatenate(all_features), np.concatenate(all_labels)


def train_one_epoch(model, data_loader, optimizer, device, loss_name, reward):
    model.train()
    total_loss, total_correct, total = 0.0, 0, 0
    for x, y in data_loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        if loss_name == "deep_gambler":
            loss = deep_gambler_loss(logits, y, reward)
            pred = logits[:, :-1].argmax(dim=1)
        else:
            loss = torch.nn.functional.cross_entropy(logits, y)
            pred = logits.argmax(dim=1)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item()) * len(x)
        total_correct += int((pred == y).sum().item())
        total += len(x)
    return {"loss": total_loss / total, "accuracy": total_correct / total}


def pack_scores(scores):
    names = np.asarray(sorted(scores), dtype="<U64")
    values = np.stack([scores[name].astype(np.float32) for name in names], axis=1)
    return names, values


def main():
    args = parse_args()
    set_seed(args.seed)
    check_downloads()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_split = load_cifar10(train=True)
    test_split = load_cifar10(train=False)
    near_split = load_cifar100(train=False)
    mid_split = load_svhn_test()

    rng = np.random.default_rng(args.seed)
    chosen = np.arange(len(train_split.images))
    if args.train_items is not None and len(chosen) > args.train_items:
        chosen = rng.choice(chosen, size=args.train_items, replace=False)
    rng.shuffle(chosen)
    val_len = max(1000, int(0.1 * len(chosen)))
    val_idx = chosen[:val_len]
    train_idx = chosen[val_len:]
    train_dataset = ArrayImageDataset(
        train_split.images[train_idx],
        train_split.labels[train_idx],
        seed=args.seed,
        augment=True,
    )
    val_dataset = ArrayImageDataset(
        train_split.images[val_idx],
        train_split.labels[val_idx],
        seed=args.seed,
        augment=False,
    )
    test_dataset = ArrayImageDataset(test_split.images, test_split.labels, max_items=args.eval_items, seed=args.seed + 1)
    near_dataset = ArrayImageDataset(near_split.images, near_split.labels, max_items=args.eval_items, seed=args.seed + 2)
    mid_dataset = ArrayImageDataset(mid_split.images, mid_split.labels, max_items=args.eval_items, seed=args.seed + 3)

    num_classes = 11 if args.loss == "deep_gambler" else 10
    model = build_model(args.model, num_classes=num_classes).to(device)
    if args.optimizer == "sgd":
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=5e-4,
            nesterov=True,
        )
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    history = []
    for epoch in range(1, args.epochs + 1):
        stats = train_one_epoch(model, loader(train_dataset, args.batch_size, True), optimizer, device, args.loss, args.reward)
        scheduler.step()
        stats["epoch"] = epoch
        history.append(stats)
        print(json.dumps(stats), flush=True)

    train_logits, train_features, train_labels = collect(model, loader(train_dataset, args.batch_size), device)
    val_logits, val_features, val_labels = collect(model, loader(val_dataset, args.batch_size), device)
    test_logits, test_features, test_labels = collect(model, loader(test_dataset, args.batch_size), device)
    near_logits, near_features, near_labels = collect(model, loader(near_dataset, args.batch_size), device)
    mid_logits, mid_features, mid_labels = collect(model, loader(mid_dataset, args.batch_size), device)

    geometry = fit_geometry(
        train_features,
        train_labels,
        train_logits,
        model.classifier.weight.detach().cpu().numpy(),
        model.classifier.bias.detach().cpu().numpy(),
        reward=args.reward,
    )
    test_score_names, test_scores = pack_scores(compute_all_scores(test_logits, test_features, geometry))
    near_score_names, near_scores = pack_scores(compute_all_scores(near_logits, near_features, geometry))
    mid_score_names, mid_scores = pack_scores(compute_all_scores(mid_logits, mid_features, geometry))

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "args": vars(args), "history": history}, output.with_suffix(".pt"))
    np.savez_compressed(
        output,
        train_logits=train_logits,
        train_features=train_features,
        train_labels=train_labels,
        val_logits=val_logits,
        val_features=val_features,
        val_labels=val_labels,
        test_logits=test_logits,
        test_features=test_features,
        test_labels=test_labels,
        near_logits=near_logits,
        near_features=near_features,
        near_labels=near_labels,
        mid_logits=mid_logits,
        mid_features=mid_features,
        mid_labels=mid_labels,
        test_score_names=test_score_names,
        test_scores=test_scores,
        near_score_names=near_score_names,
        near_scores=near_scores,
        mid_score_names=mid_score_names,
        mid_scores=mid_scores,
        classifier_weight=model.classifier.weight.detach().cpu().numpy(),
        classifier_bias=model.classifier.bias.detach().cpu().numpy(),
        loss=np.array(args.loss),
        reward=np.array(args.reward),
        model_name=np.array(args.model),
    )
    print(f"wrote {output}", flush=True)


if __name__ == "__main__":
    main()
