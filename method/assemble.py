"""Assemble a benchmark method directory from finished training runs.

results/cifar10_csf/<name>/run_<i>/{train_pool,test_pool}.npz is what the
evaluators read. ``keep`` restricts the confidence columns (e.g. an MSR-only
baseline built from the same runs).
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
METHODS_ROOT = REPO_ROOT / "results" / "cifar10_csf"
POOL_FILES = ("train_pool.npz", "test_pool.npz")


def _filtered(src, keep):
    data = np.load(src, allow_pickle=False)
    names = [str(n) for n in data["confidence_names"]]
    conf = data["confidence"]
    if keep:
        missing = [k for k in keep if k not in names]
        if missing:
            raise SystemExit(f"{src}: columns not found: {missing}")
        sel = [names.index(k) for k in keep]
        names = [names[j] for j in sel]
        conf = conf[:, sel]
    return {
        "class_scores": data["class_scores"],
        "confidence": conf,
        "confidence_names": np.asarray(names, dtype="<U64"),
        "pool_digest": data["pool_digest"],
    }


def assemble(name, run_dirs, methods_root=METHODS_ROOT, keep=None, description=""):
    method_dir = Path(methods_root) / name
    if method_dir.exists():
        shutil.rmtree(method_dir)
    sources = []
    for i, run_dir in enumerate(run_dirs):
        run_dir = Path(run_dir)
        dst = method_dir / f"run_{i}"
        dst.mkdir(parents=True)
        for pool_file in POOL_FILES:
            if (run_dir / pool_file).exists():
                np.savez_compressed(dst / pool_file, **_filtered(run_dir / pool_file, keep))
        meta_path = run_dir / "run_meta.json"
        if meta_path.exists():
            shutil.copy(meta_path, dst / "source_run_meta.json")
        sources.append(str(run_dir))
    (method_dir / "METHOD.json").write_text(
        json.dumps({"name": name, "description": description, "runs": sources, "columns": keep or "all"}, indent=2) + "\n"
    )
    print(f"assembled {method_dir} from {len(sources)} runs", flush=True)
    return method_dir


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--keep", nargs="*", default=None)
    p.add_argument("--methods-root", default=str(METHODS_ROOT))
    p.add_argument("--description", default="")
    a = p.parse_args()
    assemble(a.name, a.runs, a.methods_root, a.keep, a.description)


if __name__ == "__main__":
    main()
