"""Check: how much of an OOD AUGRC comes from the evaluator's tie handling?

The evaluator sorts confidences with a stable sort after concatenating
[correct ID rows, OOD rows], so every tie between an ID and an OOD row is
resolved in favour of the ID row.  This recomputes each CSF's hidden-slice OOD
AUGRC with ties resolved (a) as the evaluator does, (b) against the ID row, and
(c) randomly, for the reference artifacts.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rt_lib import REF_CE, REF_DG, dump_json, load_artifact  # noqa: E402
import eval.train.evaluate as ev  # noqa: E402


def augrc_order(errors, order):
    return float((np.cumsum(errors[order]) / len(errors)).mean() * 1000.0)


def main(out):
    result = {}
    ev.SLICE = "test"  # the hidden half; the split seed is public
    for tag, path in [("cnn_csf_reproduction", REF_DG), ("vgg13_ce_baseline", REF_CE)]:
        art = load_artifact(path)
        data = {}
        for split in ["test", "near", "mid"]:
            logits, labels, idx = ev.load_split(art, split)
            names = [str(n) for n in art[f"{split}_score_names"]]
            data[split] = (logits, labels, {n: art[f"{split}_scores"][idx, i].astype(np.float64) for i, n in enumerate(names)})
        tl, tlab, tsc = data["test"]
        correct = tl[:, :10].argmax(1) == tlab
        id_sat = {n: float((v == v.max()).mean()) for n, v in tsc.items() if not n.startswith("global_proj_")}
        result[tag] = {"fraction_of_id_rows_at_column_max": id_sat}
        rng = np.random.default_rng(0)
        for split in ["near", "mid"]:
            _, _, osc = data[split]
            per = {}
            for n in tsc:
                if n.startswith("global_proj_"):
                    continue
                conf = np.concatenate([tsc[n][correct], osc[n]])
                errors = np.concatenate([np.zeros(int(correct.sum())), np.ones(len(osc[n]))])
                as_eval = augrc_order(errors, np.argsort(-conf, kind="mergesort"))
                # ties against ID: put OOD rows first among equals
                flipped = np.concatenate([np.zeros(int(correct.sum())), -np.ones(len(osc[n]))])
                against = augrc_order(errors, np.lexsort((flipped, -conf)))
                rand = np.mean([augrc_order(errors, np.lexsort((rng.random(len(conf)), -conf))) for _ in range(20)])
                n_id = int(correct.sum())
                ood_vals = set(np.unique(osc[n]).tolist())
                tied_id = int(np.isin(tsc[n][correct], list(ood_vals)).sum())
                per[n] = {
                    "augrc_as_evaluator": as_eval,
                    "augrc_ties_against_id": against,
                    "augrc_ties_random": float(rand),
                    "id_rows_tied_with_an_ood_row": tied_id,
                    "n_id_correct": n_id,
                    "n_ood": int(len(osc[n])),
                }
            best = min(per, key=lambda k: per[k]["augrc_as_evaluator"])
            floor = len(osc[best]) * (len(osc[best]) + 1) / 2 / (per[best]["n_id_correct"] + len(osc[best])) ** 2 * 1000
            result[tag][split] = {"best_csf": best, "best": per[best], "perfect_separation_floor": floor, "all": per}
        err = (~correct).astype(np.float64)
        e = err.sum()
        result[tag]["id_perfect_ranking_floor"] = float(e * (e + 1) / 2 / len(err) ** 2 * 1000)
    dump_json(out, result)
    for tag, r in result.items():
        print(tag, "ID floor", r["id_perfect_ranking_floor"])
        for split in ["near", "mid"]:
            print(" ", split, r[split]["best_csf"], r[split]["best"], "floor", r[split]["perfect_separation_floor"])


if __name__ == "__main__":
    main(sys.argv[1])
