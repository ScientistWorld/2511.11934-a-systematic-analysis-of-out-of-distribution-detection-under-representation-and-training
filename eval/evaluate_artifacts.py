import argparse
import json
from pathlib import Path

import numpy as np

from eval.metrics import aurc, augrc, auroc


EXPERIMENTS = {
    "cifar10_id_failure": ("test", None),
    "cifar10_near_ood": ("test", "near"),
    "cifar10_mid_ood": ("test", "mid"),
}
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARTIFACT = REPO_ROOT / "results" / "cifar10_csf" / "artifacts.npz"
DEFAULT_OUTPUT = REPO_ROOT / "scoring" / "scores.json"
DEFAULT_RESULTS_DIR = REPO_ROOT / "results" / "cifar10_csf"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("artifact", nargs="?", default=str(DEFAULT_ARTIFACT))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--method-name", default="cnn_csf_reproduction")
    parser.add_argument("--append", action="store_true", help="merge this artifact's scores into an existing scores.json")
    parser.add_argument(
        "--include-projection-ablation",
        action="store_true",
        help="also write projection-filtering deltas; disabled by default until this ablation is reproduced",
    )
    return parser.parse_args()


def load_split(data, split):
    return data[f"{split}_logits"], data[f"{split}_features"], data[f"{split}_labels"]


def load_scores(data, split):
    name_key = f"{split}_score_names"
    score_key = f"{split}_scores"
    if name_key not in data.files or score_key not in data.files:
        raise SystemExit(
            f"Artifact is missing {name_key}/{score_key}; rerun scripts/method.sh "
            "so the method writes confidence-score outputs before evaluation."
        )
    names = [str(name) for name in data[name_key]]
    values = data[score_key]
    if values.ndim != 2 or values.shape[1] != len(names):
        raise SystemExit(f"Malformed score matrix for {split}: {values.shape} vs {len(names)} names")
    return {name: values[:, i] for i, name in enumerate(names)}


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
        # The paper's OOD protocol ranks OOD samples against correctly
        # classified ID samples; ID misclassifications are handled by the
        # separate ID failure-detection experiment.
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
    best_method = min(candidates, key=candidates.get)
    return best_method, candidates[best_method]


def summarize_highest(metrics, suffix):
    candidates = {k[: -len(suffix)]: v for k, v in metrics.items() if k.endswith(suffix)}
    best_method = max(candidates, key=candidates.get)
    return best_method, candidates[best_method]


def keep_metrics(metrics, names, required=()):
    missing = [name for name in required if name not in metrics]
    if missing:
        raise SystemExit(f"Required metrics missing from artifact-derived scores: {', '.join(missing)}")
    return {name: float(metrics[name]) for name in names if name in metrics}


def main():
    args = parse_args()
    data = np.load(args.artifact, allow_pickle=False)
    loss_name = str(data["loss"]) if "loss" in data.files else ""

    split_scores = {}
    split_payload = {}
    for split in ["test", "near", "mid"]:
        logits, features, labels = load_split(data, split)
        split_payload[split] = (logits, labels)
        split_scores[split] = load_scores(data, split)

    output = Path(args.output)
    if args.append and output.exists():
        scores = json.loads(output.read_text())
    else:
        scores = {"experiments": {}}
    details = {"experiments": {}}
    test_logits, test_labels = split_payload["test"]
    id_metrics = evaluate_id(test_logits, test_labels, split_scores["test"])
    best, value = summarize_best({k: v for k, v in id_metrics.items() if not k.startswith("global_proj_")}, "_augrc")
    _, best_aurc = summarize_best({k: v for k, v in id_metrics.items() if not k.startswith("global_proj_")}, "_aurc")
    required_id = ["deep_gambler_margin_augrc", "deep_gambler_reservation_augrc"] if loss_name == "deep_gambler" else []
    id_summary = keep_metrics(
        id_metrics,
        [
            "classification_accuracy",
            "msr_aurc",
            "gen_aurc",
            "energy_aurc",
            "deep_gambler_margin_aurc",
            "deep_gambler_reservation_aurc",
            "msr_augrc",
            "gen_augrc",
            "energy_augrc",
            "deep_gambler_margin_augrc",
            "deep_gambler_reservation_augrc",
        ],
        required=required_id,
    )
    id_summary["best_augrc"] = float(value)
    id_summary["best_aurc"] = float(best_aurc)
    id_summary["best_is_probabilistic"] = float(best in {"msr", "gen", "entropy"})
    scores["experiments"].setdefault("cifar10_id_failure", {"results": {}})
    scores["experiments"]["cifar10_id_failure"].setdefault("results", {})[args.method_name] = id_summary
    details["experiments"]["cifar10_id_failure"] = {"best_method": best, "all_metrics": id_metrics}

    for exp_name, (_, ood_split) in EXPERIMENTS.items():
        if ood_split is None:
            continue
        ood_metrics = evaluate_ood(test_logits, test_labels, split_scores["test"], split_scores[ood_split])
        best, value = summarize_best({k: v for k, v in ood_metrics.items() if not k.startswith("global_proj_")}, "_augrc")
        _, best_ood_auroc = summarize_highest(
            {k: v for k, v in ood_metrics.items() if not k.startswith("global_proj_")},
            "_ood_auroc",
        )
        summary_names = [
            "id_classification_accuracy",
            "msr_augrc",
            "msr_ood_auroc",
            "energy_augrc",
            "energy_ood_auroc",
            "ctmmean_augrc",
            "ctmmean_ood_auroc",
            "fdbd_augrc",
            "fdbd_ood_auroc",
            "nnguide_augrc",
            "nnguide_ood_auroc",
            "pca_recerror_augrc",
            "pca_recerror_ood_auroc",
            "global_proj_energy_augrc",
            "global_proj_energy_ood_auroc",
            "global_proj_ctmmean_augrc",
            "global_proj_ctmmean_ood_auroc",
            "global_proj_nnguide_augrc",
            "global_proj_nnguide_ood_auroc",
            "global_proj_pca_recerror_augrc",
            "global_proj_pca_recerror_ood_auroc",
        ]
        ood_summary = keep_metrics(ood_metrics, summary_names)
        ood_summary["best_augrc"] = float(value)
        ood_summary["best_ood_auroc"] = float(best_ood_auroc)
        ood_summary["best_is_geometry_aware"] = float(best in {"ctm", "ctmmean", "fdbd", "nnguide", "mahalanobis", "pca_recerror"})
        scores["experiments"].setdefault(exp_name, {"results": {}})
        scores["experiments"][exp_name].setdefault("results", {})[args.method_name] = ood_summary
        details["experiments"][exp_name] = {"best_method": best, "all_metrics": ood_metrics}

    if args.include_projection_ablation:
        projection = {}
        for exp_name in ["cifar10_near_ood", "cifar10_mid_ood"]:
            metrics = scores["experiments"][exp_name]["results"][args.method_name]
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
        scores["experiments"]["projection_filtering_ablation"].setdefault("results", {})[args.method_name] = projection
        details["experiments"]["projection_filtering_ablation"] = {"all_metrics": projection}
    else:
        scores["experiments"].pop("projection_filtering_ablation", None)

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(scores, indent=2, sort_keys=True) + "\n")
    DEFAULT_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (DEFAULT_RESULTS_DIR / "eval_details.json").write_text(json.dumps(details, indent=2, sort_keys=True) + "\n")
    print(json.dumps(scores, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
