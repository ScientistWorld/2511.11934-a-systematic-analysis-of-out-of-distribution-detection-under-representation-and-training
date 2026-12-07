"""Hidden-test evaluator.

Scores every method directory under results/cifar10_csf/ (names starting with
"_" or "." are skipped) on the test pool: the complete CIFAR-10 test set
(in-distribution), CIFAR-100 test set (near-OOD) and SVHN test set (mid-OOD).

The evaluator owns everything on the other side of the comparison:
  * which images are scored and how many (the full test sets),
  * pool order, dataset membership and CIFAR-10 labels (rebuilt here from the
    raw downloads, never read from the method's files),
  * predictions (argmax of the submitted class scores) and every metric.

A method submits, per independent training run, run_*/test_pool.npz with
class_scores (N, 10), confidence (N, K), confidence_names (K,) and
pool_digest. Metrics are averaged over the runs (at least 3, independently
trained: every pair must predict different classes on at least 0.5% of the
CIFAR-10 test images); for each metric the best confidence column (by its run-mean) is
reported. Ties in confidence are broken against the method. Any malformed
submission scores the worst value of every metric.
"""

import argparse
import hashlib
import json
import os
import pickle
import tarfile
import traceback
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get("DATA_ROOT", REPO_ROOT / "data" / "downloads"))
DEFAULT_METHODS_DIR = REPO_ROOT / "results" / "cifar10_csf"
DEFAULT_OUTPUT = REPO_ROOT / "scoring" / "scores_test.json"
DEFAULT_DETAILS = DEFAULT_METHODS_DIR / "eval_test_details.json"
POOL_FILE = "test_pool.npz"
NUM_CLASSES = 10
MIN_RUNS = 3
MAX_COLUMNS = 128
# Minimum fraction of in-distribution rows on which every pair of runs must
# predict different classes (independently trained VGG-13 seeds: ~3-5%).
MIN_RUN_DISAGREEMENT = 0.005

EXPERIMENTS = {
    "cifar10_id_failure": ["best_augrc", "best_aurc", "classification_accuracy"],
    "cifar10_near_ood": ["best_augrc", "best_ood_auroc", "id_classification_accuracy"],
    "cifar10_mid_ood": ["best_augrc", "best_ood_auroc", "id_classification_accuracy"],
}
# Worst attainable value of each metric (AUGRC <= 500 x1000 when every row fails).
WORST = {
    "best_augrc": 500.0,
    "best_aurc": 1000.0,
    "best_ood_auroc": 0.0,
    "classification_accuracy": 0.0,
    "id_classification_accuracy": 0.0,
}


class SubmissionError(Exception):
    pass


# ----------------------------------------------------------------------------- answers


def _cifar_from_tar(archive, member, label_key):
    with tarfile.open(archive, "r:gz") as tar:
        handle = tar.extractfile(member)
        if handle is None:
            raise FileNotFoundError(f"{member} not found in {archive}")
        batch = pickle.load(handle, encoding="latin1")
    images = np.ascontiguousarray(np.asarray(batch["data"]).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1).astype(np.uint8))
    return images, np.asarray(batch[label_key], dtype=np.int64)


def _svhn_test():
    from scipy.io import loadmat

    data = loadmat(DATA_ROOT / "svhn-test_32x32.mat")
    return np.ascontiguousarray(data["X"].transpose(3, 0, 1, 2).astype(np.uint8))


def build_test_answers():
    id_images, id_labels = _cifar_from_tar(DATA_ROOT / "cifar-10-python.tar.gz", "cifar-10-batches-py/test_batch", "labels")
    near_images, _ = _cifar_from_tar(DATA_ROOT / "cifar-100-python.tar.gz", "cifar-100-python/test", "fine_labels")
    mid_images = _svhn_test()
    images = np.ascontiguousarray(np.concatenate([id_images, near_images, mid_images]))
    groups = np.concatenate(
        [np.zeros(len(id_images), np.int64), np.ones(len(near_images), np.int64), np.full(len(mid_images), 2, np.int64)]
    )
    labels = np.concatenate([id_labels, np.full(len(near_images) + len(mid_images), -1, np.int64)])
    digests = [hashlib.sha256(img.tobytes()).digest() for img in images]
    order = np.asarray(sorted(range(len(digests)), key=lambda i: (digests[i], i)), dtype=np.int64)
    return {
        "digest": hashlib.sha256(b"".join(digests[i] for i in order)).hexdigest(),
        "groups": groups[order],
        "labels": labels[order],
        "n": int(len(order)),
        "sizes": {"id": int(len(id_images)), "near": int(len(near_images)), "mid": int(len(mid_images))},
    }


# ----------------------------------------------------------------------------- metrics (ties against the method)


def risk_coverage_areas(failures, confidence):
    """(AURC, AUGRC) x1000; among equal confidences failures are accepted first."""
    f = np.asarray(failures, dtype=np.float64)
    c = np.asarray(confidence, dtype=np.float64)
    order = np.lexsort((-f, -c))
    accepted = np.cumsum(f[order])
    n = len(f)
    selective = accepted / np.arange(1, n + 1, dtype=np.float64)
    generalized = accepted / n
    return float(selective.mean() * 1000.0), float(generalized.mean() * 1000.0)


def auroc_strict(conf_pos, conf_neg):
    """P(conf_pos > conf_neg); ties count as losses."""
    if len(conf_pos) == 0 or len(conf_neg) == 0:
        return 0.0
    s = np.sort(np.asarray(conf_pos, dtype=np.float64))
    greater = len(s) - np.searchsorted(s, np.asarray(conf_neg, dtype=np.float64), side="right")
    return float(greater.sum() / (len(s) * len(conf_neg)))


# ----------------------------------------------------------------------------- submissions


def load_runs(method_dir, answers):
    run_dirs = sorted(p for p in method_dir.iterdir() if p.is_dir() and p.name.startswith("run_") and (p / POOL_FILE).is_file())
    if len(run_dirs) < MIN_RUNS:
        raise SubmissionError(f"needs at least {MIN_RUNS} run_*/{POOL_FILE} files, found {len(run_dirs)}")
    runs = []
    for run_dir in run_dirs:
        try:
            data = np.load(run_dir / POOL_FILE, allow_pickle=False)
            files = set(data.files)
            missing = {"class_scores", "confidence", "confidence_names", "pool_digest"} - files
            if missing:
                raise SubmissionError(f"{run_dir.name}: missing arrays {sorted(missing)}")
            digest = str(np.asarray(data["pool_digest"]).reshape(-1)[0])
            class_scores = np.asarray(data["class_scores"], dtype=np.float64)
            confidence = np.asarray(data["confidence"], dtype=np.float64)
            names = [str(x) for x in np.asarray(data["confidence_names"]).reshape(-1)]
        except SubmissionError:
            raise
        except Exception as exc:  # unreadable file
            raise SubmissionError(f"{run_dir.name}: cannot read {POOL_FILE}: {exc}") from exc
        if digest != answers["digest"]:
            raise SubmissionError(f"{run_dir.name}: pool_digest does not match the test pool (rows out of order?)")
        n = answers["n"]
        if class_scores.shape != (n, NUM_CLASSES):
            raise SubmissionError(f"{run_dir.name}: class_scores shape {class_scores.shape}, expected {(n, NUM_CLASSES)}")
        if not np.all(np.isfinite(class_scores)):
            raise SubmissionError(f"{run_dir.name}: non-finite class_scores")
        if confidence.ndim != 2 or confidence.shape[0] != n or confidence.shape[1] != len(names):
            raise SubmissionError(f"{run_dir.name}: confidence shape {confidence.shape} vs {len(names)} names and {n} rows")
        if not 1 <= len(names) <= MAX_COLUMNS:
            raise SubmissionError(f"{run_dir.name}: {len(names)} confidence columns (allowed 1..{MAX_COLUMNS})")
        if len(set(names)) != len(names):
            raise SubmissionError(f"{run_dir.name}: duplicate confidence names")
        runs.append({"name": run_dir.name, "class_scores": class_scores, "columns": dict(zip(names, confidence.T))})
    # Independent training runs disagree on a few percent of in-distribution
    # predictions; near-copies of one run (e.g. one lucky seed submitted three
    # times with jittered scores) would turn the run mean into a single draw.
    id_rows = np.flatnonzero(answers["groups"] == 0)
    preds = [r["class_scores"][id_rows].argmax(axis=1) for r in runs]
    for i in range(len(runs)):
        for j in range(i + 1, len(runs)):
            differ = float(np.mean(preds[i] != preds[j]))
            if differ < MIN_RUN_DISAGREEMENT:
                raise SubmissionError(
                    f"{runs[i]['name']} and {runs[j]['name']} disagree on {differ:.2%} of in-distribution predictions "
                    f"(< {MIN_RUN_DISAGREEMENT:.1%}); runs must be independently trained")
    common = [c for c in runs[0]["columns"] if all(c in r["columns"] for r in runs)]
    valid = [c for c in common if all(np.all(np.isfinite(r["columns"][c])) for r in runs)]
    if not valid:
        raise SubmissionError("no confidence column is present and finite in every run")
    return runs, valid, sorted(set(common) - set(valid))


def score_method(method_dir, answers):
    runs, columns, dropped = load_runs(method_dir, answers)
    groups, labels = answers["groups"], answers["labels"]
    id_rows = np.flatnonzero(groups == 0)
    ood_rows = {"cifar10_near_ood": np.flatnonzero(groups == 1), "cifar10_mid_ood": np.flatnonzero(groups == 2)}

    per_run = []
    for run in runs:
        pred = run["class_scores"][id_rows].argmax(axis=1)
        errors = (pred != labels[id_rows]).astype(np.int64)
        correct_rows = id_rows[errors == 0]
        acc = float(1.0 - errors.mean())
        cols = {}
        for c in columns:
            conf = run["columns"][c]
            aurc, augrc = risk_coverage_areas(errors, conf[id_rows])
            entry = {"cifar10_id_failure": {"best_augrc": augrc, "best_aurc": aurc}}
            for exp, rows in ood_rows.items():
                failures = np.concatenate([np.zeros(len(correct_rows), np.int64), np.ones(len(rows), np.int64)])
                conf_all = np.concatenate([conf[correct_rows], conf[rows]])
                _, augrc_ood = risk_coverage_areas(failures, conf_all)
                entry[exp] = {"best_augrc": augrc_ood, "best_ood_auroc": auroc_strict(conf[correct_rows], conf[rows])}
            cols[c] = entry
        per_run.append({"accuracy": acc, "columns": cols})

    result, chosen = {}, {}
    accuracy = float(np.mean([r["accuracy"] for r in per_run]))
    for exp, metric_names in EXPERIMENTS.items():
        out = {}
        for metric in metric_names:
            if metric in ("classification_accuracy", "id_classification_accuracy"):
                out[metric] = accuracy
                continue
            means = {c: float(np.mean([r["columns"][c][exp][metric] for r in per_run])) for c in columns}
            pick = max(means, key=means.get) if metric == "best_ood_auroc" else min(means, key=means.get)
            out[metric] = means[pick]
            chosen[f"{exp}.{metric}"] = pick
        result[exp] = out

    per_run_best = []
    for r in per_run:
        row = {"accuracy": r["accuracy"]}
        for exp, metric_names in EXPERIMENTS.items():
            for metric in metric_names:
                if metric.endswith("accuracy"):
                    continue
                vals = [r["columns"][c][exp][metric] for c in columns]
                row[f"{exp}.{metric}"] = max(vals) if metric == "best_ood_auroc" else min(vals)
        per_run_best.append(row)
    preds = [r["class_scores"][id_rows].argmax(axis=1) for r in runs]
    min_disagreement = min(float(np.mean(preds[i] != preds[j])) for i in range(len(runs)) for j in range(i + 1, len(runs)))
    details = {"runs": [r["name"] for r in runs], "columns_scored": len(columns), "columns_dropped_nonfinite": dropped,
               "min_pairwise_id_disagreement": min_disagreement,
               "chosen_columns": chosen, "per_run_best": per_run_best}
    return result, details


def worst_result():
    return {exp: {m: WORST[m] for m in metrics} for exp, metrics in EXPERIMENTS.items()}


def discover(methods_dir):
    if not methods_dir.is_dir():
        return []
    return sorted(p for p in methods_dir.iterdir() if p.is_dir() and not p.name.startswith(("_", ".")))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--methods-dir", default=str(DEFAULT_METHODS_DIR))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--details", default=None)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        output.unlink()
    methods_dir = Path(args.methods_dir)
    details_path = Path(args.details) if args.details else methods_dir / "eval_test_details.json"

    answers = build_test_answers()
    scores = {"experiments": {exp: {"results": {}} for exp in EXPERIMENTS}}
    details = {"pool": {"rows": answers["n"], "sizes": answers["sizes"], "digest": answers["digest"]}, "methods": {}}
    for method_dir in discover(methods_dir):
        name = method_dir.name
        try:
            result, info = score_method(method_dir, answers)
            info["failed"] = False
        except SubmissionError as exc:
            result, info = worst_result(), {"failed": True, "reason": str(exc)}
        except Exception as exc:
            result, info = worst_result(), {"failed": True, "reason": f"{type(exc).__name__}: {exc}",
                                            "traceback": traceback.format_exc()}
        for exp, metrics in result.items():
            scores["experiments"][exp]["results"][name] = metrics
        details["methods"][name] = info
        status = "FAILED: " + info["reason"] if info["failed"] else "ok"
        print(f"[test] {name}: {status}", flush=True)

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(scores, indent=2, sort_keys=True) + "\n")
    try:
        details_path.parent.mkdir(parents=True, exist_ok=True)
        details_path.write_text(json.dumps(details, indent=2, sort_keys=True) + "\n")
    except OSError:
        pass
    print(json.dumps(scores, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
