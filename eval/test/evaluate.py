import argparse
import json
import re
from pathlib import Path

import numpy as np


SLICE = "test"
SPLIT_SEED = 251111934
DEFAULT_ARTIFACT_DIR = Path("/home/user/results/cifar10_csf")
DETAILS_PATH = Path("/home/user/results/cifar10_csf/eval_test_details.json")
TRAIN_DETAILS_PATH = Path("/home/user/results/cifar10_csf/eval_train_details.json")
COMPAT_METHOD_NAMES = {
    "artifacts.npz": "cnn_csf_reproduction",
    "ce_artifacts.npz": "vgg13_ce_baseline",
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("artifact", nargs="?", help="single artifact .npz to score")
    parser.add_argument("positional_method_name", nargs="?", help="optional method name for a single artifact")
    parser.add_argument("--output", default="/home/user/scoring/scores_test.json")
    parser.add_argument("--method-name", help="method name for a single artifact")
    parser.add_argument("--artifact-dir", default=str(DEFAULT_ARTIFACT_DIR))
    parser.add_argument("--train-scores", default="/home/user/scoring/scores_train.json")
    parser.add_argument("--train-details", default=str(TRAIN_DETAILS_PATH))
    parser.add_argument("--append", action="store_true", help="merge scores into an existing output file")
    parser.add_argument(
        "--include-projection-ablation",
        action="store_true",
        help="also write projection-filtering deltas when the artifact contains the required detector scores",
    )
    return parser.parse_args()


def risk_coverage(errors, confidence):
    errors = np.asarray(errors).astype(np.float64)
    confidence = np.asarray(confidence).astype(np.float64)
    order = np.argsort(-confidence, kind="mergesort")
    accepted_errors = np.cumsum(errors[order])
    coverage_count = np.arange(1, len(errors) + 1, dtype=np.float64)
    selective_risk = accepted_errors / coverage_count
    generalized_risk = accepted_errors / len(errors)
    return selective_risk, generalized_risk


def aurc(errors, confidence):
    selective_risk, _ = risk_coverage(errors, confidence)
    return float(selective_risk.mean() * 1000.0)


def augrc(errors, confidence):
    _, generalized_risk = risk_coverage(errors, confidence)
    return float(generalized_risk.mean() * 1000.0)


def auroc(labels, confidence):
    labels = np.asarray(labels).astype(bool)
    confidence = np.asarray(confidence)
    pos = confidence[labels]
    neg = confidence[~labels]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    values = np.concatenate([pos, neg])
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(values) + 1)
    rank_sum = ranks[: len(pos)].sum()
    return float((rank_sum - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def sanitize_name(name):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_") or "method"


def scalar_string(value):
    arr = np.asarray(value)
    if arr.shape == ():
        return str(arr.item())
    if arr.size == 1:
        return str(arr.reshape(-1)[0])
    return ""


def read_manifest(artifact_dir):
    manifest = artifact_dir / "artifact_manifest.json"
    if not manifest.exists():
        return {}
    payload = json.loads(manifest.read_text())
    if isinstance(payload, dict):
        if "artifacts" in payload and isinstance(payload["artifacts"], list):
            return {
                str(item["artifact"]): str(item["method_name"])
                for item in payload["artifacts"]
                if isinstance(item, dict) and "artifact" in item and "method_name" in item
            }
        return {str(k): str(v) for k, v in payload.items()}
    raise SystemExit(f"Unsupported artifact manifest format: {manifest}")


def method_name_for(path, data, manifest, explicit=None):
    if explicit:
        return explicit
    if "method_name" in data.files:
        embedded = scalar_string(data["method_name"])
        if embedded:
            return sanitize_name(embedded)
    if path.name in manifest:
        return sanitize_name(manifest[path.name])
    if str(path) in manifest:
        return sanitize_name(manifest[str(path)])
    if path.name in COMPAT_METHOD_NAMES:
        return COMPAT_METHOD_NAMES[path.name]
    return sanitize_name(path.stem)


def discover_artifacts(artifact_dir):
    manifest = read_manifest(artifact_dir)
    paths = sorted(p for p in artifact_dir.glob("*.npz") if p.is_file())
    if not paths:
        raise SystemExit(f"No .npz artifacts found in {artifact_dir}")
    entries = {}
    for path in paths:
        data = np.load(path, allow_pickle=False)
        name = method_name_for(path, data, manifest)
        if name in entries:
            raise SystemExit(f"Duplicate discovered method name {name!r}; add artifact_manifest.json to disambiguate")
        entries[name] = path
    return entries


def train_score_methods(train_scores_path):
    path = Path(train_scores_path)
    if not path.exists():
        raise SystemExit(f"{path} does not exist; run scripts/evaluate_train.sh first or pass an artifact explicitly")
    payload = json.loads(path.read_text())
    methods = set()
    for exp_payload in payload.get("experiments", {}).values():
        methods.update(exp_payload.get("results", {}).keys())
    if not methods:
        raise SystemExit(f"No methods found in {path}")
    return sorted(methods)


def train_detail_artifacts(train_details_path):
    path = Path(train_details_path)
    if not path.exists():
        return {}
    payload = json.loads(path.read_text())
    artifacts = {}
    for method_name, method_payload in payload.get("methods", {}).items():
        artifact = method_payload.get("artifact")
        if artifact:
            artifacts[method_name] = Path(artifact)
    return artifacts


def entries_matching_train(train_scores_path, train_details_path, artifact_dir):
    required = train_score_methods(train_scores_path)
    by_method = discover_artifacts(artifact_dir)
    detail_paths = train_detail_artifacts(train_details_path)
    entries = []
    missing = []
    for method_name in required:
        path = detail_paths.get(method_name) or by_method.get(method_name)
        if path is None or not path.exists():
            missing.append(method_name)
        else:
            entries.append((path, method_name))
    if missing:
        raise SystemExit(
            "Could not find artifacts for train-scored methods: "
            + ", ".join(missing)
            + ". Add results/cifar10_csf/artifact_manifest.json or rerun train evaluation."
        )
    return entries


def split_indices(labels):
    labels = np.asarray(labels)
    rng = np.random.default_rng(SPLIT_SEED)
    train_chunks = []
    test_chunks = []
    if labels.ndim == 1 and labels.size:
        for label in sorted(np.unique(labels).tolist()):
            idx = np.flatnonzero(labels == label)
            idx = idx[rng.permutation(len(idx))]
            midpoint = len(idx) // 2
            train_chunks.append(idx[:midpoint])
            test_chunks.append(idx[midpoint:])
    else:
        idx = rng.permutation(len(labels))
        midpoint = len(idx) // 2
        train_chunks.append(idx[:midpoint])
        test_chunks.append(idx[midpoint:])
    selected = train_chunks if SLICE == "train" else test_chunks
    if not selected:
        return np.array([], dtype=np.int64)
    return np.sort(np.concatenate(selected).astype(np.int64))


def load_split(data, split):
    logits = data[f"{split}_logits"]
    labels = data[f"{split}_labels"]
    idx = split_indices(labels)
    return logits[idx], labels[idx], idx


def load_scores(data, split, idx):
    name_key = f"{split}_score_names"
    score_key = f"{split}_scores"
    if name_key not in data.files or score_key not in data.files:
        raise SystemExit(
            f"Artifact is missing {name_key}/{score_key}; rerun the method so it writes confidence-score outputs."
        )
    names = [str(name) for name in data[name_key]]
    values = data[score_key]
    if values.ndim != 2 or values.shape[1] != len(names):
        raise SystemExit(f"Malformed score matrix for {split}: {values.shape} vs {len(names)} names")
    return {name: values[idx, i] for i, name in enumerate(names)}


def evaluate_id(logits, labels, scores):
    pred = logits[:, :10].argmax(axis=1)
    errors = (pred != labels).astype(np.int64)
    result = {"classification_accuracy": float((1 - errors).mean())}
    for name, confidence in scores.items():
        result[f"{name}_aurc"] = aurc(errors, confidence)
        result[f"{name}_augrc"] = augrc(errors, confidence)
    return result


def evaluate_ood(id_logits, id_labels, id_scores, ood_scores):
    id_pred = id_logits[:, :10].argmax(axis=1)
    id_errors = (id_pred != id_labels).astype(np.int64)
    id_correct = id_errors == 0
    ood_errors = np.ones(len(next(iter(ood_scores.values()))), dtype=np.int64)
    result = {"id_classification_accuracy": float((1 - id_errors).mean())}
    for name in id_scores:
        id_successes = np.zeros(int(id_correct.sum()), dtype=np.int64)
        errors = np.concatenate([id_successes, ood_errors])
        confidence = np.concatenate([id_scores[name][id_correct], ood_scores[name]])
        result[f"{name}_aurc"] = aurc(errors, confidence)
        result[f"{name}_augrc"] = augrc(errors, confidence)
        is_id = np.concatenate([np.ones_like(id_successes), np.zeros_like(ood_errors)])
        result[f"{name}_ood_auroc"] = auroc(is_id, confidence)
    return result


def summarize_best(metrics, suffix):
    candidates = {k[: -len(suffix)]: v for k, v in metrics.items() if k.endswith(suffix)}
    if not candidates:
        raise SystemExit(f"No candidate metrics ending in {suffix}")
    best_method = min(candidates, key=candidates.get)
    return best_method, candidates[best_method]


def keep_metrics(metrics, names, required=()):
    missing = [name for name in required if name not in metrics]
    if missing:
        raise SystemExit(f"Required metrics missing from artifact-derived scores: {', '.join(missing)}")
    return {name: float(metrics[name]) for name in names if name in metrics}


def evaluate_artifact(path, method_name):
    data = np.load(path, allow_pickle=False)
    loss_name = scalar_string(data["loss"]) if "loss" in data.files else ""

    split_scores = {}
    split_payload = {}
    split_indices_payload = {}
    for split in ["test", "near", "mid"]:
        logits, labels, idx = load_split(data, split)
        split_payload[split] = (logits, labels)
        split_indices_payload[split] = {
            "count": int(len(idx)),
            "first_index": int(idx[0]) if len(idx) else None,
            "last_index": int(idx[-1]) if len(idx) else None,
        }
        split_scores[split] = load_scores(data, split, idx)

    scores = {"experiments": {}}
    details = {
        "slice": SLICE,
        "artifact": str(path),
        "method_name": method_name,
        "split_seed": SPLIT_SEED,
        "split_indices": split_indices_payload,
        "experiments": {},
    }

    test_logits, test_labels = split_payload["test"]
    id_metrics = evaluate_id(test_logits, test_labels, split_scores["test"])
    best, value = summarize_best({k: v for k, v in id_metrics.items() if not k.startswith("global_proj_")}, "_augrc")
    required_id = ["deep_gambler_margin_augrc", "deep_gambler_reservation_augrc"] if loss_name == "deep_gambler" else []
    id_summary = keep_metrics(
        id_metrics,
        [
            "classification_accuracy",
            "msr_augrc",
            "gen_augrc",
            "energy_augrc",
            "deep_gambler_margin_augrc",
            "deep_gambler_reservation_augrc",
        ],
        required=required_id,
    )
    id_summary["best_augrc"] = float(value)
    id_summary["best_is_probabilistic"] = float(best in {"msr", "gen", "entropy"})
    scores["experiments"]["cifar10_id_failure"] = {"results": {method_name: id_summary}}
    details["experiments"]["cifar10_id_failure"] = {"best_method": best, "all_metrics": id_metrics}

    for exp_name, ood_split in [("cifar10_near_ood", "near"), ("cifar10_mid_ood", "mid")]:
        ood_metrics = evaluate_ood(test_logits, test_labels, split_scores["test"], split_scores[ood_split])
        best, value = summarize_best({k: v for k, v in ood_metrics.items() if not k.startswith("global_proj_")}, "_augrc")
        ood_summary = keep_metrics(
            ood_metrics,
            [
                "id_classification_accuracy",
                "msr_augrc",
                "energy_augrc",
                "ctmmean_augrc",
                "fdbd_augrc",
                "nnguide_augrc",
                "pca_recerror_augrc",
                "global_proj_energy_augrc",
                "global_proj_ctmmean_augrc",
                "global_proj_nnguide_augrc",
                "global_proj_pca_recerror_augrc",
            ],
        )
        ood_summary["best_augrc"] = float(value)
        ood_summary["best_is_geometry_aware"] = float(
            best in {"ctm", "ctmmean", "fdbd", "nnguide", "mahalanobis", "pca_recerror"}
        )
        scores["experiments"][exp_name] = {"results": {method_name: ood_summary}}
        details["experiments"][exp_name] = {"best_method": best, "all_metrics": ood_metrics}

    return scores, details


def merge_scores(base, update):
    for exp_name, exp_payload in update["experiments"].items():
        base["experiments"].setdefault(exp_name, {"results": {}})
        base["experiments"][exp_name].setdefault("results", {}).update(exp_payload.get("results", {}))
    return base


def maybe_add_projection(scores, details, method_name):
    projection = {}
    for exp_name in ["cifar10_near_ood", "cifar10_mid_ood"]:
        metrics = scores["experiments"][exp_name]["results"][method_name]
        for detector in ["ctmmean", "nnguide", "pca_recerror", "energy"]:
            raw = metrics.get(f"{detector}_augrc")
            projected = metrics.get(f"global_proj_{detector}_augrc")
            if raw is not None and projected is not None:
                projection[f"{exp_name}_{detector}_delta"] = raw - projected
    detector_deltas = [value for key, value in projection.items() if key.endswith("_delta")]
    selected_deltas = [
        projection[key]
        for key in ["cifar10_near_ood_ctmmean_delta", "cifar10_mid_ood_ctmmean_delta"]
        if key in projection
    ]
    projection["mean_selected_delta"] = float(np.mean(selected_deltas)) if selected_deltas else 0.0
    projection["improved_detector_count"] = float(sum(value > 0 for value in detector_deltas))
    scores["experiments"].setdefault("projection_filtering_ablation", {"results": {}})
    scores["experiments"]["projection_filtering_ablation"]["results"][method_name] = projection
    details["experiments"]["projection_filtering_ablation"] = {"all_metrics": projection}


def main():
    args = parse_args()
    artifact_dir = Path(args.artifact_dir)
    output = Path(args.output)

    if args.artifact:
        path = Path(args.artifact)
        data = np.load(path, allow_pickle=False)
        manifest = read_manifest(path.parent)
        method_name = method_name_for(path, data, manifest, explicit=args.method_name or args.positional_method_name)
        entries = [(path, method_name)]
    else:
        entries = entries_matching_train(args.train_scores, args.train_details, artifact_dir)

    if args.append and output.exists():
        aggregate = json.loads(output.read_text())
    else:
        aggregate = {"experiments": {}}
    if args.append and DETAILS_PATH.exists():
        detail_payload = json.loads(DETAILS_PATH.read_text())
        detail_payload.setdefault("slice", SLICE)
        detail_payload.setdefault("methods", {})
    else:
        detail_payload = {"slice": SLICE, "methods": {}}

    for path, method_name in entries:
        method_scores, details = evaluate_artifact(path, method_name)
        if args.include_projection_ablation:
            maybe_add_projection(method_scores, details, method_name)
        aggregate = merge_scores(aggregate, method_scores)
        detail_payload["methods"][method_name] = details

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(aggregate, indent=2, sort_keys=True) + "\n")
    DETAILS_PATH.parent.mkdir(parents=True, exist_ok=True)
    DETAILS_PATH.write_text(json.dumps(detail_payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(aggregate, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
