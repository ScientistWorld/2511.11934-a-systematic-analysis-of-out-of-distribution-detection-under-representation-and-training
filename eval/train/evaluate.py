"""Public (train-side) evaluator.

Scores every method directory under results/cifar10_csf/ (names starting with
"_" or "." are skipped) on the public train pool built by data/pools.py: the
5000-image CIFAR-10 validation split (in-distribution), 5000 CIFAR-100
training images (near-OOD) and 13016 SVHN training images (mid-OOD).

Submission contract (identical to the hidden test, which uses test_pool.npz):
per independent training run, run_*/train_pool.npz with class_scores (N, 10),
confidence (N, K), confidence_names (K,) and pool_digest. At least 3
independently trained runs (every pair must predict different classes on at
least 0.5% of the in-distribution rows); metrics are averaged over runs and, for each metric, the best
confidence column (by its run-mean) is reported. Ties in confidence count
against the method. Malformed submissions get the worst value of every metric.
"""

import argparse
import json
import traceback
from pathlib import Path

import numpy as np

from data.pools import load_train_pool_with_answers


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_METHODS_DIR = REPO_ROOT / "results" / "cifar10_csf"
POOL_FILE = "train_pool.npz"
NUM_CLASSES = 10
MIN_RUNS = 3
MAX_COLUMNS = 128
MIN_DISAGREE = 0.005  # min fraction of ID rows on which two runs predict different classes
SCORED = {
    "cifar10_id_failure": ("best_augrc", "best_aurc", "classification_accuracy"),
    "cifar10_near_ood": ("best_augrc", "best_ood_auroc", "id_classification_accuracy"),
    "cifar10_mid_ood": ("best_augrc", "best_ood_auroc", "id_classification_accuracy"),
}
OOD_GROUP = {"cifar10_near_ood": 1, "cifar10_mid_ood": 2}
FAILED_VALUES = {"best_augrc": 500.0, "best_aurc": 1000.0, "best_ood_auroc": 0.0,
                 "classification_accuracy": 0.0, "id_classification_accuracy": 0.0}


class BadSubmission(Exception):
    pass


def selective_and_generalized_area(fail, conf):
    """Return (AURC, AUGRC) x1000, accepting failures first whenever confidences tie."""
    fail = np.asarray(fail, dtype=np.float64)
    conf = np.asarray(conf, dtype=np.float64)
    idx = np.lexsort((-fail, -conf))
    cum_fail = np.cumsum(fail[idx])
    total = len(fail)
    aurc = np.mean(cum_fail / np.arange(1, total + 1)) * 1000.0
    augrc = np.mean(cum_fail / total) * 1000.0
    return float(aurc), float(augrc)


def strict_auroc(id_conf, ood_conf):
    """Fraction of (ID, OOD) pairs where the ID sample is strictly more confident."""
    if len(id_conf) == 0 or len(ood_conf) == 0:
        return 0.0
    ranked = np.sort(np.asarray(id_conf, dtype=np.float64))
    wins = len(ranked) - np.searchsorted(ranked, np.asarray(ood_conf, dtype=np.float64), side="right")
    return float(wins.sum()) / (len(ranked) * len(ood_conf))


def read_submission(method_dir, digest, groups):
    n_rows = len(groups)
    candidates = sorted(d for d in method_dir.iterdir() if d.is_dir() and d.name.startswith("run_") and (d / POOL_FILE).is_file())
    if len(candidates) < MIN_RUNS:
        raise BadSubmission(f"needs at least {MIN_RUNS} run_*/{POOL_FILE} files, found {len(candidates)}")
    runs = []
    for d in candidates:
        try:
            arrays = np.load(d / POOL_FILE, allow_pickle=False)
            need = {"class_scores", "confidence", "confidence_names", "pool_digest"}
            if not need.issubset(arrays.files):
                raise BadSubmission(f"{d.name}: missing arrays {sorted(need - set(arrays.files))}")
            run_digest = str(np.asarray(arrays["pool_digest"]).reshape(-1)[0])
            cls = np.asarray(arrays["class_scores"], dtype=np.float64)
            conf = np.asarray(arrays["confidence"], dtype=np.float64)
            names = [str(x) for x in np.asarray(arrays["confidence_names"]).reshape(-1)]
        except BadSubmission:
            raise
        except Exception as exc:
            raise BadSubmission(f"{d.name}: cannot read {POOL_FILE}: {exc}") from exc
        if run_digest != digest:
            raise BadSubmission(f"{d.name}: pool_digest does not match the train pool (use data.pools.load_pool('train'))")
        if cls.shape != (n_rows, NUM_CLASSES) or not np.all(np.isfinite(cls)):
            raise BadSubmission(f"{d.name}: class_scores must be finite with shape {(n_rows, NUM_CLASSES)}, got {cls.shape}")
        if conf.ndim != 2 or conf.shape != (n_rows, len(names)):
            raise BadSubmission(f"{d.name}: confidence shape {conf.shape} does not match {n_rows} rows x {len(names)} names")
        if not 1 <= len(names) <= MAX_COLUMNS or len(set(names)) != len(names):
            raise BadSubmission(f"{d.name}: need 1..{MAX_COLUMNS} uniquely named confidence columns, got {len(names)}")
        runs.append((d.name, cls, {nm: conf[:, j] for j, nm in enumerate(names)}))
    # Independently trained runs disagree on a few percent of ID predictions;
    # near-copies of a single run are rejected.
    id_idx = np.flatnonzero(groups == 0)
    for a in range(len(runs)):
        for b in range(a + 1, len(runs)):
            frac = float(np.mean(runs[a][1][id_idx].argmax(axis=1) != runs[b][1][id_idx].argmax(axis=1)))
            if frac < MIN_DISAGREE:
                raise BadSubmission(f"{runs[a][0]} and {runs[b][0]} disagree on {frac:.2%} of in-distribution predictions "
                                    f"(< {MIN_DISAGREE:.1%}); runs must be independently trained")
    shared = [nm for nm in runs[0][2] if all(nm in r[2] for r in runs)]
    usable = [nm for nm in shared if all(np.all(np.isfinite(r[2][nm])) for r in runs)]
    if not usable:
        raise BadSubmission("no confidence column is present and finite in every run")
    return runs, usable


def evaluate_method(method_dir, digest, groups, labels):
    runs, usable = read_submission(method_dir, digest, groups)
    id_idx = np.flatnonzero(groups == 0)
    accs, tables = [], []
    for _, cls, cols in runs:
        wrong = (cls[id_idx].argmax(axis=1) != labels[id_idx]).astype(np.int64)
        accepted_id = id_idx[wrong == 0]
        accs.append(1.0 - wrong.mean())
        table = {}
        for nm in usable:
            conf = cols[nm]
            aurc, augrc = selective_and_generalized_area(wrong, conf[id_idx])
            table[(nm, "cifar10_id_failure", "best_augrc")] = augrc
            table[(nm, "cifar10_id_failure", "best_aurc")] = aurc
            for exp, g in OOD_GROUP.items():
                ood_idx = np.flatnonzero(groups == g)
                fail = np.r_[np.zeros(len(accepted_id)), np.ones(len(ood_idx))]
                _, ood_augrc = selective_and_generalized_area(fail, np.r_[conf[accepted_id], conf[ood_idx]])
                table[(nm, exp, "best_augrc")] = ood_augrc
                table[(nm, exp, "best_ood_auroc")] = strict_auroc(conf[accepted_id], conf[ood_idx])
        tables.append(table)
    acc = float(np.mean(accs))
    result, picks = {}, {}
    for exp, metrics in SCORED.items():
        result[exp] = {}
        for metric in metrics:
            if metric.endswith("accuracy"):
                result[exp][metric] = acc
                continue
            avg = {nm: float(np.mean([t[(nm, exp, metric)] for t in tables])) for nm in usable}
            best = max(avg, key=avg.get) if metric == "best_ood_auroc" else min(avg, key=avg.get)
            result[exp][metric] = avg[best]
            picks[f"{exp}.{metric}"] = best
    return result, {"runs": [r[0] for r in runs], "columns_scored": len(usable), "chosen_columns": picks,
                    "per_run_accuracy": [float(a) for a in accs]}


def main():
    parser = argparse.ArgumentParser(description="Public train-pool evaluator")
    parser.add_argument("--methods-dir", default=str(DEFAULT_METHODS_DIR))
    parser.add_argument("--output", default=str(REPO_ROOT / "scoring" / "scores_train.json"))
    parser.add_argument("--details", default=None)
    args = parser.parse_args()
    out_path = Path(args.output)
    if out_path.exists():
        out_path.unlink()
    methods_dir = Path(args.methods_dir)

    pool, groups, labels = load_train_pool_with_answers()
    payload = {"experiments": {exp: {"results": {}} for exp in SCORED}}
    info = {"pool": {"rows": len(pool), "digest": pool.digest}, "methods": {}}
    method_dirs = sorted(d for d in methods_dir.iterdir() if d.is_dir() and not d.name.startswith(("_", "."))) if methods_dir.is_dir() else []
    for method_dir in method_dirs:
        try:
            result, extra = evaluate_method(method_dir, pool.digest, groups, labels)
            extra["failed"] = False
        except BadSubmission as exc:
            result = {exp: {m: FAILED_VALUES[m] for m in metrics} for exp, metrics in SCORED.items()}
            extra = {"failed": True, "reason": str(exc)}
        except Exception as exc:
            result = {exp: {m: FAILED_VALUES[m] for m in metrics} for exp, metrics in SCORED.items()}
            extra = {"failed": True, "reason": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
        for exp, metrics in result.items():
            payload["experiments"][exp]["results"][method_dir.name] = metrics
        info["methods"][method_dir.name] = extra
        print(f"[train] {method_dir.name}: {'FAILED: ' + extra['reason'] if extra['failed'] else 'ok'}", flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    details_path = Path(args.details) if args.details else methods_dir / "eval_train_details.json"
    try:
        details_path.parent.mkdir(parents=True, exist_ok=True)
        details_path.write_text(json.dumps(info, indent=2, sort_keys=True) + "\n")
    except OSError:
        pass
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
