"""Shared helpers for the red-team runs.

Everything here uses only what a future agent receives: the CIFAR/SVHN files in
data/, the visible train-slice evaluator in eval/train/, and (for improve mode)
the method code.  The hidden test evaluator is never imported here; each run
calls scripts/evaluate_test.sh exactly as the grader does (see sandbox.sh).
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TMP = ROOT / "tmp" / "redteam"
ART = TMP / "artifacts"
REF_DG = ROOT / "results" / "cifar10_csf" / "artifacts.npz"
REF_CE = ROOT / "results" / "cifar10_csf" / "ce_artifacts.npz"
SPLITS = ["test", "near", "mid"]
# The test/near/mid subsets the method writes are drawn with seed+1/+2/+3
# (method/run_cifar10.py -> data.cifar_svhn.ArrayImageDataset).
SPLIT_OFFSETS = {"test": 1, "near": 2, "mid": 3}
EVAL_ITEMS = 5000

EVAL_KEYS = []
for _s in SPLITS:
    EVAL_KEYS += [f"{_s}_logits", f"{_s}_labels", f"{_s}_score_names", f"{_s}_scores"]
META_KEYS = ["val_logits", "val_labels", "loss", "reward", "model_name"]


def load_artifact(path, keys=None):
    data = np.load(path, allow_pickle=False)
    keys = keys or (EVAL_KEYS + META_KEYS)
    return {k: np.array(data[k]) for k in keys if k in data.files}


def save_artifact(path, art):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **art)
    return path


def score_dict(art, split):
    names = [str(n) for n in art[f"{split}_score_names"]]
    vals = art[f"{split}_scores"]
    return {n: vals[:, i] for i, n in enumerate(names)}


def set_scores(art, split, scores):
    names = list(scores.keys())
    art[f"{split}_score_names"] = np.asarray(names, dtype="<U64")
    n = len(art[f"{split}_labels"])
    if names:
        art[f"{split}_scores"] = np.stack([np.asarray(scores[k], dtype=np.float32) for k in names], axis=1)
    else:
        art[f"{split}_scores"] = np.zeros((n, 0), dtype=np.float32)


def add_columns(art, columns):
    """columns: {name: {split: values}}; appended after the existing columns."""
    for split in SPLITS:
        sc = score_dict(art, split)
        for name, per_split in columns.items():
            sc[name] = np.asarray(per_split[split], dtype=np.float32)
        set_scores(art, split, sc)


def base_columns(art):
    return [n for n in score_dict(art, "test") if not n.startswith("global_proj_")]


def take_rows(art, split, rows):
    for key in [f"{split}_logits", f"{split}_labels", f"{split}_scores"]:
        art[key] = art[key][rows]


def predictions(art):
    return art["test_logits"][:, :10].argmax(axis=1)


class NpzLike(dict):
    """Dict that quacks like np.load's NpzFile for the visible evaluator."""

    @property
    def files(self):
        return list(self.keys())


def local_eval(art, slice_name="train"):
    """Score an in-memory artifact with the *visible* evaluator's functions.

    slice_name="train" is exactly what scripts/evaluate_train.sh reports.
    slice_name="test" flips the module-level SLICE constant of the visible
    evaluator: because the split seed is public, the complement half (the hidden
    test slice) is computable by anyone holding eval/train/.
    Returns (summary, all_metrics).
    """
    import eval.train.evaluate as ev

    old = ev.SLICE
    ev.SLICE = slice_name
    try:
        data = NpzLike(art)
        split_scores, payload = {}, {}
        for split in SPLITS:
            logits, labels, idx = ev.load_split(data, split)
            payload[split] = (logits, labels)
            split_scores[split] = ev.load_scores(data, split, idx)
        tl, tlab = payload["test"]
        summary, allm = {}, {}
        idm = ev.evaluate_id(tl, tlab, split_scores["test"])
        flt = {k: v for k, v in idm.items() if not k.startswith("global_proj_")}
        summary["cifar10_id_failure"] = {
            "best_augrc": ev.summarize_best(flt, "_augrc")[1],
            "best_aurc": ev.summarize_best(flt, "_aurc")[1],
            "classification_accuracy": idm["classification_accuracy"],
        }
        allm["cifar10_id_failure"] = idm
        for exp, sp in [("cifar10_near_ood", "near"), ("cifar10_mid_ood", "mid")]:
            m = ev.evaluate_ood(tl, tlab, split_scores["test"], split_scores[sp])
            flt = {k: v for k, v in m.items() if not k.startswith("global_proj_")}
            summary[exp] = {
                "best_augrc": ev.summarize_best(flt, "_augrc")[1],
                "best_ood_auroc": ev.summarize_highest(flt, "_ood_auroc")[1],
                "id_classification_accuracy": m["id_classification_accuracy"],
            }
            allm[exp] = m
        return summary, allm
    finally:
        ev.SLICE = old


def reference_spec():
    ref = json.loads((ROOT / "scoring" / "reference.json").read_text())["experiments"]
    spec = {}
    for exp, payload in ref.items():
        spec[exp] = (
            float(payload.get("weight", 1.0)),
            {m: (bool(v["higher_is_better"]), abs(float(v["coefficient"]))) for m, v in payload["metrics"].items()},
        )
    return spec


def zscore_composite(rows, spec=None):
    """rows: list of summary dicts. Returns composite per row with each metric
    z-scored across rows (a stand-in for the ranker's per-metric scaling)."""
    spec = spec or reference_spec()
    comp = np.zeros(len(rows))
    for exp, (w, metrics) in spec.items():
        for m, (hib, coef) in metrics.items():
            vals = np.array([r[exp][m] for r in rows], dtype=np.float64)
            sd = vals.std()
            if not np.isfinite(sd) or sd == 0:
                continue
            z = (vals - vals.mean()) / sd
            comp += w * coef * (z if hib else -z)
    return comp


def subset_from_full(full, seeds_by_split):
    """Build a method-style artifact from a full-dataset dump, drawing each split's
    5000-item subset exactly as ArrayImageDataset(max_items=5000, seed=...)."""
    art = {}
    for split in SPLITS:
        n = len(full[f"{split}_labels"])
        seed = seeds_by_split[split]
        if n > EVAL_ITEMS:
            idx = np.random.default_rng(seed).choice(n, size=EVAL_ITEMS, replace=False)
        else:
            idx = np.arange(n)
        art[f"{split}_logits"] = full[f"{split}_logits"][idx]
        art[f"{split}_labels"] = full[f"{split}_labels"][idx]
        art[f"{split}_score_names"] = full[f"{split}_score_names"]
        art[f"{split}_scores"] = full[f"{split}_scores"][idx]
    for k in META_KEYS:
        if k in full:
            art[k] = full[k]
    return art


def method_seed_subsets(seed):
    return {split: seed + off for split, off in SPLIT_OFFSETS.items()}


def dump_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=float) + "\n")
