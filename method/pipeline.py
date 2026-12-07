"""Reference recipe: train independent runs and assemble a benchmark method.

For Deep Gamblers the reward o is selected on the validation split by ID
failure-detection AUGRC (paper App. E: "For Deep Gamblers, the reward is also
selected on the validation set"; FD-Shifts sweeps o in {2.2, 3, 6, 10}): one
run per candidate reward with the first seed, pick the lowest validation
AUGRC, then train the remaining seeds with it.

Training settings are the FD-Shifts CIFAR-10 VGG-13 recipe (see
method/run_cifar10.py); every default below matches it.

Example (the gym's reference):
    python -m method.pipeline --name cnn_csf_reproduction --recipe fds_dg_e300 \
        --loss deep_gambler --rewards 2.2 3 6 10 --seeds 0 1 2
"""

import argparse
import json
from pathlib import Path

from method.assemble import METHODS_ROOT, assemble
from method.run_cifar10 import main as run_main


RUNS_ROOT = METHODS_ROOT / "_runs"


def run_tag(recipe, reward, seed, loss):
    return f"{recipe}_r{reward:g}_s{seed}" if loss == "deep_gambler" else f"{recipe}_s{seed}"


def run_dir_of(args, reward, seed):
    return Path(args.runs_root) / run_tag(args.recipe, reward, seed, args.loss)


def run_argv(args, reward, seed, device=None):
    """Arguments of method.run_cifar10 for one run of this recipe (shared with the audit driver)."""
    argv = [
        "--run-dir", str(run_dir_of(args, reward, seed)),
        "--loss", args.loss,
        "--epochs", str(args.epochs),
        "--pretrain-epochs", str(args.pretrain_epochs),
        "--reward", str(reward),
        "--seed", str(seed),
        "--cutout", str(args.cutout),
        "--model", args.model,
        "--lr", str(args.lr),
        "--batch-size", str(args.batch_size),
        "--nesterov", str(args.nesterov),
    ]
    device = device or args.device
    if device:
        argv += ["--device", device]
    if args.train_limit:
        argv += ["--train-limit", str(args.train_limit)]
    return argv


def train_run(args, reward, seed):
    meta = run_main(run_argv(args, reward, seed))
    return run_dir_of(args, reward, seed), meta


def choose_reward(candidates):
    """candidates: {reward_str: run_meta} -> (reward, payload). Lowest validation ID best-CSF AUGRC wins."""
    results = {k: {"val_best_augrc": m["val_best_augrc"], "val_accuracy": m["val_accuracy"], "val_best_csf": m["val_best_csf"]}
               for k, m in candidates.items()}
    best = min(results, key=lambda k: (results[k]["val_best_augrc"], float(k)))
    return float(best), {"reward": float(best), "criterion": "validation ID best-CSF AUGRC", "candidates": results}


def selection_path(args):
    return Path(args.runs_root) / f"{args.recipe}_reward_selection.json"


def select_reward(args):
    if args.reward_from:
        return float(json.loads(Path(args.reward_from).read_text())["reward"])
    if args.loss != "deep_gambler" or len(args.rewards) == 1:
        return float(args.rewards[0])
    candidates = {f"{reward:g}": train_run(args, reward, args.seeds[0])[1] for reward in args.rewards}
    reward, payload = choose_reward(candidates)
    payload["seed"] = args.seeds[0]
    path = selection_path(args)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"reward_selection": payload}), flush=True)
    return reward


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True, help="method directory name under results/cifar10_csf/")
    p.add_argument("--recipe", required=True, help="prefix for run directories under results/cifar10_csf/_runs/")
    p.add_argument("--loss", choices=["ce", "deep_gambler"], default="deep_gambler")
    p.add_argument("--rewards", type=float, nargs="+", default=[2.2, 3.0, 6.0, 10.0])
    p.add_argument("--reward-from", default=None, help="reuse a reward_selection.json instead of sweeping")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--pretrain-epochs", type=int, default=100)
    p.add_argument("--cutout", type=int, default=16)
    p.add_argument("--model", default="vgg13")
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--nesterov", type=int, default=0)
    p.add_argument("--device", default=None)
    p.add_argument("--train-limit", type=int, default=0)
    p.add_argument("--keep", nargs="*", default=None, help="confidence columns to keep (default: all)")
    p.add_argument("--runs-root", default=str(RUNS_ROOT))
    p.add_argument("--methods-root", default=str(METHODS_ROOT))
    p.add_argument("--no-assemble", action="store_true")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    reward = select_reward(args)
    run_dirs = [train_run(args, reward, seed)[0] for seed in args.seeds]
    if not args.no_assemble:
        assemble(args.name, run_dirs, args.methods_root, args.keep,
                 description=f"recipe={args.recipe} loss={args.loss} reward={reward:g} seeds={args.seeds}")


if __name__ == "__main__":
    main()
