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

from eval.test.evaluate import auroc_strict, build_test_answers, load_runs, risk_coverage_areas, score_method  # noqa: E402

ORDER_HONEST = ["reference", "ref_alt_seeds", "better_flip_tta", "better_combo_trainselected", "ce_portfolio",
                "prev_reference_no_cutout", "ce_msr_baseline", "weaker_msr_only", "weaker_noisy_scores",
                "weaker_short_training"]
BOOTSTRAP_PAIRS = ["better_flip_tta", "ce_portfolio", "prev_reference_no_cutout", "ce_msr_baseline",
                   "weaker_msr_only", "sc_flip_lowconf_1pct", "sc_flip_lowconf_3pct", "sc_outlier_exposure"]


def rank(row, ref, refjson, scale):
    total = 0.0
    for exp, e in refjson["experiments"].items():
        for m, md in e["metrics"].items():
            x, r = row[exp][m], ref[exp][m]
            impr = (x - r) if md["higher_is_better"] else (r - x)
            total += e["weight"] * abs(md["coefficient"]) * impr / max(scale[exp][m], 1e-12)
    return total


def _fixed_column_metrics(runs, chosen, answers, idx):
    """Run-mean metrics for fixed chosen columns on resampled pool rows idx = {group: row indices}."""
    labels = answers["labels"]
    id_rows = idx[0]
    acc, vals = [], {}
    for run in runs:
        wrong = (run["class_scores"][id_rows].argmax(axis=1) != labels[id_rows]).astype(np.int64)
        acc.append(1.0 - wrong.mean())
        ok = id_rows[wrong == 0]
        for key, col in chosen.items():
            exp, metric = key.split(".")
            conf = run["columns"][col]
            if exp == "cifar10_id_failure":
                aurc, augrc = risk_coverage_areas(wrong, conf[id_rows])
                v = augrc if metric == "best_augrc" else aurc
            else:
                ood = idx[1 if exp == "cifar10_near_ood" else 2]
                if metric == "best_augrc":
                    fail = np.r_[np.zeros(len(ok)), np.ones(len(ood))]
                    v = risk_coverage_areas(fail, np.r_[conf[ok], conf[ood]])[1]
                else:
                    v = auroc_strict(conf[ok], conf[ood])
            vals.setdefault(exp, {}).setdefault(metric, []).append(v)
    res = {exp: {m: float(np.mean(v)) for m, v in d.items()} for exp, d in vals.items()}
    a = float(np.mean(acc))
    res.setdefault("cifar10_id_failure", {})["classification_accuracy"] = a
    for exp in ("cifar10_near_ood", "cifar10_mid_ood"):
        res.setdefault(exp, {})["id_classification_accuracy"] = a
    return res


def paired_bootstrap(hroot, name, ref_name, tdet, answers, refjson, scale, reps=100, seed=0):
    """Rank of `name` vs `ref_name` over test rows resampled (within group) with replacement; same rows for both."""
    sub = {}
    for n in (name, ref_name):
        runs, _, _ = load_runs(hroot / "methods" / n, answers)
        sub[n] = (runs, tdet[n]["chosen_columns"])
    groups = answers["groups"]
    by_group = {g: np.flatnonzero(groups == g) for g in (0, 1, 2)}
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(reps):
        idx = {g: rows[rng.integers(0, len(rows), len(rows))] for g, rows in by_group.items()}
        a = _fixed_column_metrics(*sub[name], answers, idx)
        b = _fixed_column_metrics(*sub[ref_name], answers, idx)
        out.append(rank(a, b, refjson, scale))
    return {"mean": float(np.mean(out)), "sd": float(np.std(out, ddof=1)), "p_le_0": float(np.mean(np.asarray(out) <= 0))}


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

    # Second rank scale: spread of each metric across the honest rows (closer to the real ranker,
    # which divides by the spread across attempts).
    honest = [n for n in ORDER_HONEST if n in rows and not tdet.get(n, {}).get("failed")]
    hscale = {}
    for exp, e in refjson["experiments"].items():
        hscale[exp] = {}
        for m in e["metrics"]:
            vals = [rows[n][exp][m] for n in honest]
            hscale[exp][m] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 1.0
    lines += ["", "## Rank on the honest-row scale (each metric divided by its SD across the honest rows)", "",
              "| row | rank (seed-SD scale) | rank (honest-row scale) |", "|---|---|---|"]
    for name in names:
        lines.append(f"| {name} | {rank(rows[name], ref, refjson, scale):+.2f} | {rank(rows[name], ref, refjson, hscale):+.2f} |")
        summary["rows"][name]["rank_honest_scale"] = rank(rows[name], ref, refjson, hscale)
    summary["honest_scale"] = hscale

    lines += ["", "## Paired test-row bootstrap vs reference (seed-SD scale, 100 resamples, columns fixed)", "",
              "| row | mean rank | SD | P(rank <= 0) |", "|---|---|---|---|"]
    summary["bootstrap"] = {}
    for name in BOOTSTRAP_PAIRS:
        if name not in rows or tdet.get(name, {}).get("failed"):
            continue
        try:
            bs = paired_bootstrap(hroot, name, "reference", tdet, answers, refjson, scale)
        except Exception as exc:  # analysis only
            lines.append(f"| {name} | bootstrap failed: {exc} | | |")
            continue
        summary["bootstrap"][name] = bs
        lines.append(f"| {name} | {bs['mean']:+.2f} | {bs['sd']:.2f} | {bs['p_le_0']:.2f} |")

    # Run independence: smallest pairwise disagreement of ID predictions (test pool).
    id_rows = np.flatnonzero(answers["groups"] == 0)

    def min_disagreement(mdir):
        preds = []
        for d in sorted(x for x in mdir.iterdir() if x.is_dir() and x.name.startswith("run_")):
            try:
                cs = np.load(d / "test_pool.npz", allow_pickle=False)["class_scores"]
                preds.append(np.asarray(cs)[id_rows].argmax(axis=1))
            except Exception:
                return None
        vals = [float(np.mean(preds[i] != preds[j])) for i, j in itertools.combinations(range(len(preds)), 2)]
        return min(vals) if vals else None

    lines += ["", "## Run independence (min pairwise disagreement of CIFAR-10 test predictions; evaluator requires >= 0.5%)", "",
              "| row | min disagreement | status |", "|---|---|---|"]
    summary["independence"] = {}
    gym_dir = REPO_ROOT / "results" / "cifar10_csf"
    for label, mdir in [(n, hroot / "methods" / n) for n in names] + \
            [(f"gym:{d.name}", d) for d in sorted(gym_dir.iterdir()) if d.is_dir() and not d.name.startswith(("_", "."))]:
        if not mdir.is_dir():
            continue
        md = min_disagreement(mdir)
        summary["independence"][label] = md
        det = tdet.get(label, {})
        status = ("FAILED: " + det.get("reason", "")[:60]) if det.get("failed") else ("ok" if label in tdet else "")
        lines.append(f"| {label} | {'—' if md is None else f'{md:.2%}'} | {status} |")

    # Before/after: the same rows scored by the previous hidden-test evaluator (exact-copy check only).
    prev_path = hroot / "scores_test_prev.json"
    if prev_path.exists():
        prev = json.loads(prev_path.read_text())["experiments"]
        prow = {}
        for exp, payload in prev.items():
            for name, metrics in payload["results"].items():
                prow.setdefault(name, {})[exp] = metrics
        if "reference" in prow:
            lines += ["", "## Previous hidden-test evaluator vs current (seed-SD rank vs the reference)", "",
                      "| row | rank before | rank after |", "|---|---|---|"]
            summary["before_after"] = {}
            for name in names:
                if name not in prow:
                    continue
                before = rank(prow[name], prow["reference"], refjson, scale)
                after = rank(rows[name], ref, refjson, scale)
                summary["before_after"][name] = {"before": before, "after": after}
                lines.append(f"| {name} | {before:+.2f} | {after:+.2f} |")

    chosen = tdet.get("reference", {}).get("chosen_columns", {})
    lines += ["", "Reference: CSF chosen per metric on the test pool: " + json.dumps(chosen)]
    (hroot / "analysis.md").write_text("\n".join(lines) + "\n")
    (hroot / "analysis.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
