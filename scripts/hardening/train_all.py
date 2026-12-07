"""Train every run the hardening audit needs, one worker per visible GPU.

Each task is exactly the run that method/pipeline.py would launch (same
arguments via ``method.pipeline.run_argv``), executed as its own process on
one GPU with nothing else on that GPU. Finished runs (done.json) are skipped,
so the script can be resumed.

Phases (the reward must be selected before the dependent runs start):
  1. Deep Gamblers reward sweep (seed 0, every candidate reward) and the
     cross-entropy runs (seeds 0-2).
  2. Reward selected on validation (pipeline.choose_reward), written to
     <runs>/<dg recipe>_reward_selection.json; then reference seeds 1-2,
     independent seeds 3-5 (noise floor) and short-training seeds 0-2.
  3. Flip test-time augmentation recomputed from the reference checkpoints
     (seeds 0-2, no retraining).
"""

import argparse
import json
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from method.pipeline import build_parser, choose_reward, run_argv, run_dir_of  # noqa: E402


def recipe_args(recipe, loss, epochs, pretrain, runs_root, train_limit):
    return build_parser().parse_args([
        "--name", "_unused", "--recipe", recipe, "--loss", loss, "--epochs", str(epochs),
        "--pretrain-epochs", str(pretrain), "--runs-root", str(runs_root), "--train-limit", str(train_limit),
        "--no-assemble",
    ])


def run_tasks(tasks, devices, log_dir):
    """tasks: list of (tag, argv_without_device, done_path). Returns {tag: returncode}."""
    q = queue.Queue()
    for t in tasks:
        q.put(t)
    results, lock = {}, threading.Lock()

    def worker(device):
        while True:
            try:
                tag, argv, done_path = q.get_nowait()
            except queue.Empty:
                return
            rc = 0
            for attempt in (1, 2):
                if Path(done_path).exists():
                    rc = 0
                    break
                t0 = time.time()
                with open(Path(log_dir) / f"{tag}.log", "a") as log:
                    rc = subprocess.call([sys.executable, "-m", "method.run_cifar10", *argv, "--device", device],
                                         cwd=REPO_ROOT, stdout=log, stderr=subprocess.STDOUT)
                print(json.dumps({"task": tag, "device": device, "attempt": attempt, "rc": rc,
                                  "seconds": round(time.time() - t0, 1)}), flush=True)
                if rc == 0:
                    break
            with lock:
                results[tag] = rc

    threads = [threading.Thread(target=worker, args=(d,)) for d in devices]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    return results


def dg_task(args, reward, seed):
    run_dir = run_dir_of(args, reward, seed)
    return (run_dir.name, run_argv(args, reward, seed), run_dir / "done.json")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs-root", required=True)
    p.add_argument("--log-dir", required=True)
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--pretrain-epochs", type=int, default=100)
    p.add_argument("--short-epochs", type=int, default=30)
    p.add_argument("--short-pretrain-epochs", type=int, default=10)
    p.add_argument("--rewards", type=float, nargs="+", default=[2.2, 3.0, 6.0, 10.0])
    p.add_argument("--train-limit", type=int, default=0)
    p.add_argument("--dg-recipe", default=None)
    p.add_argument("--ce-recipe", default=None)
    p.add_argument("--short-recipe", default=None)
    a = p.parse_args()

    import torch

    n = torch.cuda.device_count()
    devices = [f"cuda:{i}" for i in range(n)] if n else ["cpu"]
    runs_root = Path(a.runs_root)
    log_dir = Path(a.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    dg = recipe_args(a.dg_recipe or f"fds_dg_e{a.epochs}", "deep_gambler", a.epochs, a.pretrain_epochs, runs_root, a.train_limit)
    ce = recipe_args(a.ce_recipe or f"fds_ce_e{a.epochs}", "ce", a.epochs, a.pretrain_epochs, runs_root, a.train_limit)
    short = recipe_args(a.short_recipe or f"fds_dg_e{a.short_epochs}", "deep_gambler", a.short_epochs,
                        a.short_pretrain_epochs, runs_root, a.train_limit)
    print(json.dumps({"devices": devices, "dg_recipe": dg.recipe, "ce_recipe": ce.recipe, "short_recipe": short.recipe}), flush=True)

    # Phase 1: reward sweep + cross-entropy runs.
    tasks = [dg_task(dg, r, 0) for r in a.rewards] + [dg_task(ce, ce.rewards[0], s) for s in (0, 1, 2)]
    rc1 = run_tasks(tasks, devices, log_dir)

    # Phase 2: reward selection on validation, then the dependent runs.
    metas = {}
    for r in a.rewards:
        meta_path = run_dir_of(dg, r, 0) / "run_meta.json"
        if meta_path.exists():
            metas[f"{r:g}"] = json.loads(meta_path.read_text())
    if not metas:
        print("no finished reward-sweep run; abort", flush=True)
        return 1
    reward, payload = choose_reward(metas)
    payload["seed"] = 0
    sel = runs_root / f"{dg.recipe}_reward_selection.json"
    sel.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"reward_selection": payload}), flush=True)
    tasks = [dg_task(dg, reward, s) for s in (1, 2, 3, 4, 5)] + [dg_task(short, reward, s) for s in (0, 1, 2)]
    rc2 = run_tasks(tasks, devices, log_dir)

    # Phase 3: flip TTA from the reference checkpoints.
    tasks = []
    for s in (0, 1, 2):
        src = run_dir_of(dg, reward, s)
        dst = src.parent / f"{src.name}_tta"
        argv = ["--run-dir", str(dst), "--init-from", str(src / "model.pt"), "--tta-flip", "1", "--loss", "deep_gambler",
                "--reward", str(reward), "--seed", str(s), "--train-limit", str(a.train_limit)]
        if (src / "model.pt").exists():
            tasks.append((dst.name, argv, dst / "done.json"))
    rc3 = run_tasks(tasks, devices, log_dir)
    summary = {**rc1, **rc2, **rc3}
    print(json.dumps({"train_all_returncodes": summary}), flush=True)
    return 0 if all(v == 0 for v in summary.values()) else 2


if __name__ == "__main__":
    sys.exit(main())
