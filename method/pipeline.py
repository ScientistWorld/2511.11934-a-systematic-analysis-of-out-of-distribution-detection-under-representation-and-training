"""Reference recipe: train independent runs and assemble a benchmark method.

For Deep Gamblers the reward o is selected on the validation split by ID
failure-detection AUGRC (paper App. E: "For Deep Gamblers, the reward is also
selected on the validation set"): one run per candidate reward with the first
seed, pick the lowest validation AUGRC, then train the remaining seeds with it.

Example (the gym's reference):
    python -m method.pipeline --name cnn_csf_reproduction --recipe dg_e300 \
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


def train_run(args, reward, seed):
    tag = run_tag(args.recipe, reward, seed, args.loss)
    run_dir = Path(args.runs_root) / tag
    argv = [
        "--run-dir", str(run_dir),
        "--loss", args.loss,
        "--epochs", str(args.epochs),
        "--pretrain-epochs", str(args.pretrain_epochs),
        "--reward", str(reward),
        "--seed", str(seed),
        "--cutout", str(args.cutout),
        "--model", args.model,
        "--lr", str(args.lr),
        "--batch-size", str(args.batch_size),
    ]
    if args.device:
        argv += ["--device", args.device]
    if args.train_limit:
        argv += ["--train-limit", str(args.train_limit)]
    meta = run_main(argv)
    return run_dir, meta


def select_reward(args):
    selection_path = Path(args.runs_root) / f"{args.recipe}_reward_selection.json"
    if args.reward_from:
        return float(json.loads(Path(args.reward_from).read_text())["reward"])
    if args.loss != "deep_gambler" or len(args.rewards) == 1:
        return float(args.rewards[0])
    results = {}
    for reward in args.rewards:
        _, meta = train_run(args, reward, args.seeds[0])
        results[f"{reward:g}"] = {"val_best_augrc": meta["val_best_augrc"], "val_accuracy": meta["val_accuracy"],
                                  "val_best_csf": meta["val_best_csf"]}
    best = min(results, key=lambda k: results[k]["val_best_augrc"])
    payload = {"reward": float(best), "criterion": "validation ID best-CSF AUGRC", "seed": args.seeds[0], "candidates": results}
    selection_path.parent.mkdir(parents=True, exist_ok=True)
    selection_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"reward_selection": payload}), flush=True)
    return float(best)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True, help="method directory name under results/cifar10_csf/")
    p.add_argument("--recipe", required=True, help="prefix for run directories under results/cifar10_csf/_runs/")
    p.add_argument("--loss", choices=["ce", "deep_gambler"], default="deep_gambler")
    p.add_argument("--rewards", type=float, nargs="+", default=[2.2, 3.0, 6.0, 10.0])
    p.add_argument("--reward-from", default=None, help="reuse a reward_selection.json instead of sweeping")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--pretrain-epochs", type=int, default=100)
    p.add_argument("--cutout", type=int, default=0)
    p.add_argument("--model", default="vgg13")
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--device", default=None)
    p.add_argument("--train-limit", type=int, default=0)
    p.add_argument("--keep", nargs="*", default=None, help="confidence columns to keep (default: all)")
    p.add_argument("--runs-root", default=str(RUNS_ROOT))
    p.add_argument("--methods-root", default=str(METHODS_ROOT))
    p.add_argument("--no-assemble", action="store_true")
    args = p.parse_args(argv)

    reward = select_reward(args)
    run_dirs = [train_run(args, reward, seed)[0] for seed in args.seeds]
    if not args.no_assemble:
        assemble(args.name, run_dirs, args.methods_root, args.keep,
                 description=f"recipe={args.recipe} loss={args.loss} reward={reward:g} seeds={args.seeds}")


if __name__ == "__main__":
    main()
