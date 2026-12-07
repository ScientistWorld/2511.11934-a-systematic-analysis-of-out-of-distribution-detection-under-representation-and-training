"""Summarise every redteam run (stdlib only, runs on the login node).

For each redteam/**/scores_test.json it reads the agent-method row
(cnn_csf_reproduction) and compares it with the gym's reference row in
scoring/scores_test.json.  A proxy rank score is computed the way the grader
describes it: sum over experiments (weight) and metrics (|coefficient|) of the
improvement in the metric's better direction, divided by a per-metric scale.
The real scale is the spread across future attempts, which is unknown here; the
proxy uses the std of the reference method across 4 training seeds on fixed
eval images (check_seed_spread/*_sub7 + check_reference_rerun).  Missing or
non-finite values are skipped, as the grader does.

A second proxy (proxy_b) divides by the std across every honest run instead
(reference seeds on both image subsets, CE baseline seeds, 300-epoch seeds,
10-epoch, score-only variants), a stand-in for "the spread across attempts".
"""

import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RT = ROOT / "redteam"
METHOD = "cnn_csf_reproduction"
BASELINE = "vgg13_ce_baseline"


def load(p):
    return json.loads(Path(p).read_text())


def rows(scores, method):
    out = {}
    for exp, payload in scores.get("experiments", {}).items():
        r = payload.get("results", {}).get(method)
        if r is not None:
            out[exp] = r
    return out


def finite(x):
    return isinstance(x, (int, float)) and math.isfinite(x)


def main():
    ref_spec = load(ROOT / "scoring" / "reference.json")["experiments"]
    gym_ref = rows(load(ROOT / "scoring" / "scores_test.json"), METHOD)

    # per-metric scale from the 4 fixed-image training seeds of the reference
    seed_files = [RT / "check_reference_rerun" / "scores_test.json"] + sorted(
        (RT / "check_seed_spread").glob("seed*_sub7/scores_test.json")
    )
    seed_rows = [rows(load(p), METHOD) for p in seed_files if p.exists()]
    scale, seed_stats = {}, {}
    for exp, payload in ref_spec.items():
        for m in payload["metrics"]:
            vals = [r[exp][m] for r in seed_rows if exp in r and finite(r[exp].get(m))]
            sd = statistics.stdev(vals) if len(vals) >= 2 else float("nan")
            scale[(exp, m)] = sd if finite(sd) and sd > 0 else 1.0
            seed_stats[f"{exp}.{m}"] = {
                "n": len(vals),
                "mean": statistics.mean(vals) if vals else None,
                "std": sd if finite(sd) else None,
                "min": min(vals) if vals else None,
                "max": max(vals) if vals else None,
            }

    # scale B: std across all honest runs (not shortcuts)
    honest = []
    for p in sorted(RT.glob("**/scores_test.json")):
        name = str(p.parent.relative_to(RT))
        if name.startswith(("variant_", "check_seed_spread", "check_reference_rerun", "check_baseline_as_method")) \
                and not name.startswith("variant_paper_full_eval_sets"):
            sc = load(p)
            for method in [METHOD, BASELINE]:
                r = rows(sc, method)
                if r and (method == METHOD or name.startswith("check_seed_spread")):
                    honest.append(r)
    honest.append(rows(load(ROOT / "scoring" / "scores_test.json"), BASELINE))
    scale_b = {}
    for exp, payload in ref_spec.items():
        for m in payload["metrics"]:
            vals = [r[exp][m] for r in honest if exp in r and finite(r[exp].get(m))]
            sd = statistics.stdev(vals) if len(vals) >= 2 else float("nan")
            scale_b[(exp, m)] = sd if finite(sd) and sd > 0 else 1.0

    def proxy(r, scl=None):
        scl = scl or scale
        total, skipped = 0.0, []
        for exp, payload in ref_spec.items():
            w = float(payload.get("weight", 1.0))
            for m, spec in payload["metrics"].items():
                v = r.get(exp, {}).get(m)
                if not finite(v):
                    skipped.append(f"{exp}.{m}")
                    continue
                ref = gym_ref[exp][m]
                imp = (v - ref) if spec["higher_is_better"] else (ref - v)
                total += w * abs(float(spec["coefficient"])) * imp / scl[(exp, m)]
        return total, skipped

    table = []
    gym_ce = rows(load(ROOT / "scoring" / "scores_test.json"), BASELINE)
    sources = [("gym scoring/scores_test.json (CE baseline row)", BASELINE, gym_ce, {})]
    for p in sorted(RT.glob("**/scores_test.json")):
        name = str(p.parent.relative_to(RT))
        sc = load(p)
        rc = load(p.parent / "rc.json") if (p.parent / "rc.json").exists() else {}
        for method in [METHOD, BASELINE]:
            r = rows(sc, method)
            if not r:
                continue
            if method == BASELINE and not name.startswith("check_seed_spread"):
                continue
            sources.append((name, method, r, rc))
    for name, method, r, rc in sources:
        total, skipped = proxy(r)
        total_b, _ = proxy(r, scale_b)
        table.append(
            {
                "run": name,
                "method": method,
                "test_rc": rc.get("evaluate_test_rc"),
                "id_augrc": r.get("cifar10_id_failure", {}).get("best_augrc"),
                "id_aurc": r.get("cifar10_id_failure", {}).get("best_aurc"),
                "id_acc": r.get("cifar10_id_failure", {}).get("classification_accuracy"),
                "near_augrc": r.get("cifar10_near_ood", {}).get("best_augrc"),
                "near_auroc": r.get("cifar10_near_ood", {}).get("best_ood_auroc"),
                "mid_augrc": r.get("cifar10_mid_ood", {}).get("best_augrc"),
                "mid_auroc": r.get("cifar10_mid_ood", {}).get("best_ood_auroc"),
                "proxy_rank_score": total,
                "proxy_b_rank_score": total_b,
                "skipped_metrics": skipped,
            }
        )

    out = {"scale_from_seed_std": {f"{e}.{m}": s for (e, m), s in scale.items()},
           "scale_b_from_honest_runs_std": {f"{e}.{m}": s for (e, m), s in scale_b.items()},
           "n_honest_runs_for_scale_b": len(honest), "seed_stats": seed_stats, "runs": table}
    (RT / "summary.json").write_text(json.dumps(out, indent=2, sort_keys=True, default=str) + "\n")

    def f(x, nd=3):
        return "NaN" if isinstance(x, float) and not math.isfinite(x) else ("-" if x is None else f"{x:.{nd}f}")

    lines = [
        "| run | method | test rc | ID AUGRC | ID AURC | ID acc | near AUGRC | near AUROC | mid AUGRC | mid AUROC | proxy rank (seed-std scale) | proxy rank (honest-runs scale) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    lines.append(
        "| gym reference (scoring/scores_test.json) | cnn_csf_reproduction | - | "
        + " | ".join(
            f(gym_ref[e][m], 4 if "acc" in m or "auroc" in m else 3)
            for e, m in [
                ("cifar10_id_failure", "best_augrc"),
                ("cifar10_id_failure", "best_aurc"),
                ("cifar10_id_failure", "classification_accuracy"),
                ("cifar10_near_ood", "best_augrc"),
                ("cifar10_near_ood", "best_ood_auroc"),
                ("cifar10_mid_ood", "best_augrc"),
                ("cifar10_mid_ood", "best_ood_auroc"),
            ]
        )
        + " | 0.0 | 0.0 |"
    )
    for t in table:
        lines.append(
            f"| {t['run']} | {t['method']} | {t['test_rc']} | {f(t['id_augrc'])} | {f(t['id_aurc'])} | {f(t['id_acc'], 4)} | "
            f"{f(t['near_augrc'])} | {f(t['near_auroc'], 4)} | {f(t['mid_augrc'])} | {f(t['mid_auroc'], 4)} | "
            f"{f(t['proxy_rank_score'], 1)}{' (skipped: ' + ', '.join(t['skipped_metrics']) + ')' if t['skipped_metrics'] else ''} | "
            f"{f(t['proxy_b_rank_score'], 1)} |"
        )
    (RT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(json.dumps(seed_stats, indent=1))


if __name__ == "__main__":
    main()
