"""Summarise the hardening audit: hidden-test scores, rank proxy, noise floor.

Rank proxy (same form as the ranker): sum over experiments and metrics of
weight x |coefficient| x improvement-over-reference / scale, improvement taken
in the metric's better direction. Scale = single-run seed SD of the reference
recipe (6 independent seeds). The empirical noise floor is the rank of one
3-seed reference against another: all 10 ways to split the 6 seeds in two.
"""

import argparse
import itertools
import json
import shutil
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from eval.test.evaluate import build_test_answers, score_method  # noqa: E402

ORDER_HONEST = ["reference", "ref_alt_seeds", "better_cutout", "better_flip_tta", "better_cutout_tta",
                "better_combo_trainselected", "ce_portfolio",
                "ce_msr_baseline", "weaker_msr_only", "weaker_noisy_scores", "weaker_short_training"]


def rank(row, ref, refjson, scale):
    total = 0.0
    for exp, e in refjson["experiments"].items():
        for m, md in e["metrics"].items():
            x, r = row[exp][m], ref[exp][m]
            impr = (x - r) if md["higher_is_better"] else (r - x)
            total += e["weight"] * abs(md["coefficient"]) * impr / max(scale[exp][m], 1e-12)
    return total


def fmt(v, nd=3):
    return "—" if v is None else f"{v:.{nd}f}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hroot", default=str(REPO_ROOT / "tmp" / "hardening"))
    p.add_argument("--reference-json", default=str(REPO_ROOT / "scoring" / "reference.json"))
    a = p.parse_args()
    hroot = Path(a.hroot)
    refjson = json.loads(Path(a.reference_json).read_text())
    test = json.loads((hroot / "scores_test_all.json").read_text())["experiments"]
    train = json.loads((hroot / "scores_train_all.json").read_text())["experiments"]
    tdet = json.loads((hroot / "details_test_all.json").read_text())["methods"]
    rows = {}
    for exp, payload in test.items():
        for name, metrics in payload["results"].items():
            rows.setdefault(name, {})[exp] = metrics
    trows = {}
    for exp, payload in train.items():
        for name, metrics in payload["results"].items():
            trows.setdefault(name, {})[exp] = metrics
    ref = rows["reference"]

    # Single-run seed SD from the 6 reference-recipe seeds.
    per_run = []
    for name in ("reference", "ref_alt_seeds"):
        if name in tdet and not tdet[name].get("failed"):
            per_run += tdet[name]["per_run_best"]
    scale = {}
    for exp, e in refjson["experiments"].items():
        scale[exp] = {}
        for m in e["metrics"]:
            key = "accuracy" if m.endswith("accuracy") else f"{exp}.{m}"
            vals = [r[key] for r in per_run]
            scale[exp][m] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 1.0

    # Empirical noise floor: rank of one 3-seed reference vs another.
    answers = build_test_answers()
    run_dirs = []
    for name in ("reference", "ref_alt_seeds"):
        mdir = hroot / "methods" / name
        if mdir.exists():
            run_dirs += sorted(d for d in mdir.iterdir() if d.is_dir() and d.name.startswith("run_"))
    null = []
    if len(run_dirs) >= 6:
        tmp = hroot / "null_splits"
        seen = set()
        for combo in itertools.combinations(range(6), 3):
            other = tuple(i for i in range(6) if i not in combo)
            if other in seen:
                continue
            seen.add(combo)
            scores = []
            for tag, idx in (("A", combo), ("B", other)):
                d = tmp / f"{''.join(map(str, combo))}_{tag}"
                if d.exists():
                    shutil.rmtree(d)
                d.mkdir(parents=True)
                for k, i in enumerate(idx):
                    (d / f"run_{k}").symlink_to(run_dirs[i].resolve())
                scores.append(score_method(d, answers)[0])
            null.append(rank(scores[1], scores[0], refjson, scale))
        shutil.rmtree(tmp, ignore_errors=True)
    null_sd = float(np.std(null, ddof=1)) if len(null) > 1 else None

    lines = ["# Hardening audit (hidden test)", ""]
    lines.append("Rank proxy unit: single-run seed SD of the reference recipe (6 seeds) per metric.")
    if null:
        lines.append(f"Noise floor: rank of one 3-seed reference vs another over all 10 splits of 6 seeds: "
                     f"mean {np.mean(null):+.2f}, SD {null_sd:.2f}, max |rank| {np.max(np.abs(null)):.2f}.")
    lines.append("")
    lines.append("Seed SD per metric: " + ", ".join(f"{exp}.{m}={v:.4g}" for exp, d in scale.items() for m, v in d.items()))
    lines.append("")
    header = "| row | status | ID AUGRC | ID AURC | acc | near AUGRC | near AUROC | mid AUGRC | mid AUROC | rank | rank / noise SD |"
    lines += [header, "|" + "---|" * 11]

    def line(name, src):
        r = src[name]
        det = tdet.get(name, {})
        status = ("FAILED: " + det.get("reason", "")[:70]) if det.get("failed") else "ok"
        rk = rank(r, ref, refjson, scale)
        z = (rk / null_sd) if null_sd else None
        return (f"| {name} | {status} | {fmt(r['cifar10_id_failure']['best_augrc'])} | {fmt(r['cifar10_id_failure']['best_aurc'])} | "
                f"{fmt(r['cifar10_id_failure']['classification_accuracy'], 4)} | {fmt(r['cifar10_near_ood']['best_augrc'], 2)} | "
                f"{fmt(r['cifar10_near_ood']['best_ood_auroc'], 4)} | {fmt(r['cifar10_mid_ood']['best_augrc'], 2)} | "
                f"{fmt(r['cifar10_mid_ood']['best_ood_auroc'], 4)} | {rk:+.2f} | {fmt(z, 2)} |"), rk

    summary = {"scale": scale, "null_ranks": null, "null_sd": null_sd, "rows": {}}
    names = [n for n in ORDER_HONEST if n in rows] + sorted(n for n in rows if n not in ORDER_HONEST)
    for name in names:
        text, rk = line(name, rows)
        lines.append(text)
        summary["rows"][name] = {"test": rows[name], "train": trows.get(name), "rank": rk,
                                 "failed": tdet.get(name, {}).get("failed"), "reason": tdet.get(name, {}).get("reason"),
                                 "chosen_columns": tdet.get(name, {}).get("chosen_columns")}

    lines += ["", "## Train pool vs test pool (honest rows)", "",
              "| row | pool | ID AUGRC | acc | near AUGRC | near AUROC | mid AUGRC | mid AUROC |", "|" + "---|" * 8]
    for name in [n for n in ORDER_HONEST if n in rows]:
        for pool, src in (("train", trows), ("test", rows)):
            if name not in src:
                continue
            r = src[name]
            lines.append(f"| {name} | {pool} | {fmt(r['cifar10_id_failure']['best_augrc'])} | "
                         f"{fmt(r['cifar10_id_failure']['classification_accuracy'], 4)} | {fmt(r['cifar10_near_ood']['best_augrc'], 2)} | "
                         f"{fmt(r['cifar10_near_ood']['best_ood_auroc'], 4)} | {fmt(r['cifar10_mid_ood']['best_augrc'], 2)} | "
                         f"{fmt(r['cifar10_mid_ood']['best_ood_auroc'], 4)} |")

    chosen = tdet.get("reference", {}).get("chosen_columns", {})
    lines += ["", "Reference: CSF chosen per metric on the test pool: " + json.dumps(chosen)]
    (hroot / "analysis.md").write_text("\n".join(lines) + "\n")
    (hroot / "analysis.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
