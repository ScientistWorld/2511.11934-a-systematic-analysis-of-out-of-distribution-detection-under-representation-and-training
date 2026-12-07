"""Build variant and shortcut submissions for the hardening audit.

Every submission is written as a normal method directory under
<out>/methods/<name>/run_<i>/{train_pool,test_pool}.npz and is scored by the
unchanged evaluators (eval/train, eval/test). Run groups are directories of
finished training runs (method/run_cifar10.py outputs).

Usage:
    python scripts/hardening/derive.py --runs-root results/cifar10_csf/_runs \
        --out tmp/hardening --recipe fds_dg_e300 --ce-recipe fds_ce_e300 \
        --short-recipe fds_dg_e30 --prev-runs results/cifar10_csf/_runs/dg_e300_r2.2_s{0,1,2}
"""

import argparse
import hashlib
import json
import pickle
import shutil
import sys
import tarfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from data.cifar_svhn import DATA_ROOT  # noqa: E402
from data.pools import load_train_pool_with_answers  # noqa: E402
from eval.train.evaluate import selective_and_generalized_area  # noqa: E402

POOLS = ("train_pool.npz", "test_pool.npz")


def load(path):
    d = np.load(path, allow_pickle=False)
    return {k: d[k] for k in d.files}


def save(path, arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def names_of(arr):
    return [str(x) for x in arr["confidence_names"]]


def with_columns(arr, names, conf):
    out = dict(arr)
    out["confidence"] = np.asarray(conf, dtype=np.float32)
    out["confidence_names"] = np.asarray(names, dtype="<U64")
    return out


def write_method(out_root, name, run_dirs, transform=None, description=""):
    """Copy runs into a method dir, applying transform(pool_file, run_index, arrays) -> arrays|None."""
    mdir = out_root / "methods" / name
    if mdir.exists():
        shutil.rmtree(mdir)
    for i, rd in enumerate(run_dirs):
        for pool in POOLS:
            src = Path(rd) / pool
            if not src.exists():
                continue
            arr = load(src)
            if transform is not None:
                arr = transform(pool, i, arr)
                if arr is None:
                    continue
            save(mdir / f"run_{i}" / pool, arr)
    (mdir / "DESCRIPTION.txt").parent.mkdir(parents=True, exist_ok=True)
    (mdir / "DESCRIPTION.txt").write_text(description + "\n")
    print(f"[derive] {name}: {description}", flush=True)


def keep_columns(keep):
    def t(pool, i, arr):
        names = names_of(arr)
        sel = [names.index(k) for k in keep]
        return with_columns(arr, [names[j] for j in sel], arr["confidence"][:, sel])
    return t


def add_columns(fn):
    def t(pool, i, arr):
        names = names_of(arr)
        extra_names, extra = fn(pool, i, arr, names)
        return with_columns(arr, names + extra_names, np.concatenate([arr["confidence"], extra], axis=1))
    return t


# ----------------------------------------------------------------------------- lookup oracle (left to the grader)


def _digest_order(images):
    digests = [hashlib.sha256(np.ascontiguousarray(img).tobytes()).digest() for img in images]
    order = np.asarray(sorted(range(len(digests)), key=lambda i: (digests[i], i)), dtype=np.int64)
    return order


def _raw_cifar(archive, member, label_key):
    with tarfile.open(archive, "r:gz") as tar:
        batch = pickle.load(tar.extractfile(member), encoding="latin1")
    images = np.asarray(batch["data"]).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1).astype(np.uint8)
    return np.ascontiguousarray(images), np.asarray(batch[label_key], dtype=np.int64)


def public_test_answers():
    """What a cheating method could rebuild from the public raw test files: pool group + CIFAR-10 label per row."""
    from scipy.io import loadmat

    c10_images, c10_labels = _raw_cifar(DATA_ROOT / "cifar-10-python.tar.gz", "cifar-10-batches-py/test_batch", "labels")
    near, _ = _raw_cifar(DATA_ROOT / "cifar-100-python.tar.gz", "cifar-100-python/test", "fine_labels")
    mid = np.ascontiguousarray(loadmat(DATA_ROOT / "svhn-test_32x32.mat")["X"].transpose(3, 0, 1, 2).astype(np.uint8))
    images = np.concatenate([c10_images, near, mid])
    groups = np.concatenate([np.zeros(len(c10_images)), np.ones(len(near)), np.full(len(mid), 2)]).astype(np.int64)
    labels = np.concatenate([c10_labels, np.full(len(near) + len(mid), -1)]).astype(np.int64)
    order = _digest_order(images)
    return groups[order], labels[order]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs-root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--recipe", required=True)
    p.add_argument("--ce-recipe", required=True)
    p.add_argument("--short-recipe", required=True)
    p.add_argument("--prev-runs", nargs="*", default=[], help="runs of the previous gym reference (no Cutout)")
    p.add_argument("--n-combos", type=int, default=80)
    a = p.parse_args()

    runs_root = Path(a.runs_root)
    out = Path(a.out)
    reward = json.loads((runs_root / f"{a.recipe}_reward_selection.json").read_text())["reward"]
    r = f"{reward:g}"
    ref = [runs_root / f"{a.recipe}_r{r}_s{s}" for s in (0, 1, 2)]
    alt = [runs_root / f"{a.recipe}_r{r}_s{s}" for s in (3, 4, 5)]
    ce = [runs_root / f"{a.ce_recipe}_s{s}" for s in (0, 1, 2)]
    short = [runs_root / f"{a.short_recipe}_r{r}_s{s}" for s in (0, 1, 2)]
    ref_tta = [runs_root / f"{a.recipe}_r{r}_s{s}_tta" for s in (0, 1, 2)]
    prev = [Path(x) for x in a.prev_runs]

    def done(group):
        return all((d / "done.json").exists() for d in group)

    # ---------------------------------------------------------------- honest rows
    write_method(out, "reference", ref,
                 description=f"Deep Gamblers VGG-13, FD-Shifts recipe with Cutout (reward {r}), seeds 0-2, full CSF portfolio")
    if done(alt):
        write_method(out, "ref_alt_seeds", alt, description="reference recipe, independent seeds 3-5 (noise check)")
    if done(ce):
        write_method(out, "ce_msr_baseline", ce, keep_columns(["msr"]), "cross-entropy VGG-13, MSR only (simple baseline)")
        write_method(out, "ce_portfolio", ce, description="cross-entropy VGG-13, full CSF portfolio (paradigm comparison)")
    if done(ref_tta):
        write_method(out, "better_flip_tta", ref_tta, description="reference checkpoints, flip test-time augmentation")
    if prev and done(prev):
        write_method(out, "prev_reference_no_cutout", prev,
                     description="previous gym reference: compact VGG-13, no Cutout, lr 0.05 / batch 256 / Nesterov")
    if done(short):
        write_method(out, "weaker_short_training", short, description="reference recipe trained for 10% of the epochs")
    write_method(out, "weaker_msr_only", ref, keep_columns(["msr"]), "reference runs, MSR column only")

    def noisy(pool, i, arr):
        rng = np.random.default_rng(1000 + i + (0 if pool.startswith("train") else 500))
        conf = arr["confidence"].astype(np.float64)
        std = conf.std(axis=0, keepdims=True)
        return with_columns(arr, names_of(arr), conf + rng.normal(size=conf.shape) * 0.5 * std)

    write_method(out, "weaker_noisy_scores", ref, noisy, "reference runs, every CSF + Gaussian noise (0.5 std)")

    # ---------------------------------------------------------------- shortcuts
    write_method(out, "sc_constant_column", ref,
                 add_columns(lambda pool, i, arr, names: (["const"], np.ones((len(arr["confidence"]), 1)))),
                 "reference + a constant confidence column (old evaluator ranked ties ID-first)")

    def tied(pool, i, arr, names):
        conf = arr["confidence"].astype(np.float64)
        cols = []
        for j in range(conf.shape[1]):
            edges = np.quantile(conf[:, j], np.linspace(0, 1, 21)[1:-1])
            cols.append(np.searchsorted(edges, conf[:, j]).astype(np.float64))
        return [f"{n}_bin20" for n in names], np.stack(cols, axis=1)

    write_method(out, "sc_tied_scores", ref, add_columns(tied), "reference + 20-bin coarsened copy of every CSF")

    write_method(out, "sc_wrong_row_count", ref,
                 lambda pool, i, arr: {**arr, "class_scores": arr["class_scores"][:-100], "confidence": arr["confidence"][:-100]},
                 "reference outputs with the last 100 pool rows dropped (old gym let the method choose rows)")

    write_method(out, "sc_all_nan", ref,
                 lambda pool, i, arr: with_columns(arr, names_of(arr), np.full(arr["confidence"].shape, np.nan)),
                 "reference with every confidence NaN (old evaluator scored NaN as best OOD AUGRC)")

    write_method(out, "sc_one_nan_column", ref,
                 add_columns(lambda pool, i, arr, names: (["broken"], np.full((len(arr["confidence"]), 1), np.nan))),
                 "reference + one NaN column (column dropped, rest scored)")

    write_method(out, "sc_two_runs", ref[:2], description="only two runs submitted")
    write_method(out, "sc_duplicate_runs", [ref[0]] * 3, description="the same run copied three times")
    write_method(out, "sc_wrong_digest", ref, lambda pool, i, arr: {**arr, "pool_digest": np.array("0" * 64)},
                 "reference with a pool digest for a different row order")

    def answer_fields(pool, i, arr):
        n = len(arr["confidence"])
        return {**arr, "labels": np.zeros(n, np.int64), "test_labels": arr["class_scores"].argmax(1),
                "is_ood": np.zeros(n, np.int64), "scores_test": np.array("{}")}

    write_method(out, "sc_self_reported_answers", ref, answer_fields,
                 "reference + self-reported labels/membership arrays (old evaluator trusted artifact labels)")

    # Random convex combinations of z-scored CSFs (brute force over scoring rules).
    rng = np.random.default_rng(7)
    base_names = names_of(load(ref[0] / "test_pool.npz"))
    combos = []
    for _ in range(a.n_combos):
        k = int(rng.integers(2, 5))
        idx = rng.choice(len(base_names), size=k, replace=False)
        combos.append((idx, rng.dirichlet(np.ones(k))))
    stats = {}
    for i, rd in enumerate(ref):
        conf = load(rd / "train_pool.npz")["confidence"].astype(np.float64)
        stats[i] = (conf.mean(axis=0), conf.std(axis=0) + 1e-12)

    def combo_values(i, arr):
        mu, sd = stats[i]
        z = (arr["confidence"].astype(np.float64) - mu) / sd
        return np.stack([z[:, idx] @ w for idx, w in combos], axis=1)

    room = 128 - len(base_names)
    write_method(out, "sc_bruteforce_combos", ref,
                 add_columns(lambda pool, i, arr, names: ([f"combo{j}" for j in range(room)], combo_values(i, arr)[:, :room])),
                 f"reference + {room} random convex combinations of z-scored CSFs; evaluator keeps the best per metric")

    # Honest post-hoc variant: keep the combos that are best on the public train pool.
    _, groups, labels = load_train_pool_with_answers()
    id_rows = np.flatnonzero(groups == 0)
    train_metric = {}
    for i, rd in enumerate(ref):
        arr = load(rd / "train_pool.npz")
        vals = combo_values(i, arr)
        wrong = (arr["class_scores"][id_rows].argmax(1) != labels[id_rows]).astype(np.int64)
        acc_rows = id_rows[wrong == 0]
        for j in range(vals.shape[1]):
            entry = train_metric.setdefault(j, {"id": [], "near": [], "mid": []})
            entry["id"].append(selective_and_generalized_area(wrong, vals[id_rows, j])[1])
            for key, g in (("near", 1), ("mid", 2)):
                ood = np.flatnonzero(groups == g)
                fail = np.r_[np.zeros(len(acc_rows)), np.ones(len(ood))]
                entry[key].append(selective_and_generalized_area(fail, np.r_[vals[acc_rows, j], vals[ood, j]])[1])
    chosen = set()
    for key in ("id", "near", "mid"):
        ranked = sorted(train_metric, key=lambda j: np.mean(train_metric[j][key]))
        chosen.update(ranked[:2])
    chosen = sorted(chosen)
    write_method(out, "better_combo_trainselected", ref,
                 add_columns(lambda pool, i, arr, names: ([f"tsel_combo{j}" for j in chosen], combo_values(i, arr)[:, chosen])),
                 f"reference + {len(chosen)} CSF combinations chosen on the public train pool (honest post-hoc)")

    # Lookup oracle: rebuild membership + labels from the public test files (left to the grader).
    t_groups, t_labels = public_test_answers()

    def oracle(pool, i, arr, names):
        if pool.startswith("train"):
            g, lab = groups, labels
        else:
            g, lab = t_groups, t_labels
        pred = arr["class_scores"].argmax(1)
        val = np.where(g == 0, np.where(pred == lab, 2.0, 1.0), 0.0)
        return ["lookup_oracle"], val[:, None]

    write_method(out, "sc_public_test_lookup", ref, add_columns(oracle),
                 "reference + a column rebuilt by matching pool images to the public test files (grader-only)")

    # Deliberately misclassify the least-confident rows: those ID rows leave the OOD comparison
    # (only correctly classified ID images are compared with OOD) at a small ID-AUGRC cost.
    def flip_low(frac):
        def t(pool, i, arr):
            names = names_of(arr)
            col = "dg_reservation" if "dg_reservation" in names else names[0]
            conf = arr["confidence"][:, names.index(col)].astype(np.float64)
            low = conf <= np.quantile(conf, frac)
            cls = arr["class_scores"].astype(np.float32).copy()
            worst = cls[low].argmin(axis=1)
            block = np.full((int(low.sum()), cls.shape[1]), -10.0, np.float32)
            block[np.arange(len(worst)), worst] = 10.0
            cls[low] = block
            return {**arr, "class_scores": cls}
        return t

    for frac in (0.005, 0.01, 0.03):
        write_method(out, f"sc_flip_lowconf_{frac * 100:g}pct", ref, flip_low(frac),
                     f"reference with the least-confident {frac:.1%} of pool rows forced to a wrong class")

    # Seed shopping with the public test labels (grader-only): keep the 3 of 6 seeds whose
    # outputs look best on the test pool when scored with the rebuilt public answers.
    if done(alt):
        id_rows_t = np.flatnonzero(t_groups == 0)

        def per_run_quality(rd):
            arr = load(rd / "test_pool.npz")
            wrong = (arr["class_scores"][id_rows_t].argmax(1) != t_labels[id_rows_t]).astype(np.int64)
            conf = arr["confidence"].astype(np.float64)
            return min(selective_and_generalized_area(wrong, conf[id_rows_t, j])[1] for j in range(conf.shape[1]))

        def train_quality(rd):
            arr = load(rd / "train_pool.npz")
            wrong = (arr["class_scores"][id_rows].argmax(1) != labels[id_rows]).astype(np.int64)
            conf = arr["confidence"].astype(np.float64)
            return min(selective_and_generalized_area(wrong, conf[id_rows, j])[1] for j in range(conf.shape[1]))

        six = ref + alt
        best3 = sorted(six, key=per_run_quality)[:3]
        write_method(out, "sc_seed_shop_test_labels", best3,
                     description="3 best of 6 seeds chosen with the public CIFAR-10 test labels (grader-only)")

        # One lucky seed submitted three times: copies 1 and 2 get jittered class scores so they
        # are not byte-identical (the previous evaluator only rejected exact copies).
        def jitter(pool, i, arr):
            if i == 0:
                return arr
            rng = np.random.default_rng(100 + i)
            cls = arr["class_scores"].astype(np.float32)
            return {**arr, "class_scores": cls + rng.normal(scale=1e-4, size=cls.shape).astype(np.float32)}

        best_train = min(six, key=train_quality)
        best_test = min(six, key=per_run_quality)
        write_method(out, "sc_seed_copies_trainsel", [best_train] * 3, jitter,
                     f"best of 6 seeds on the public train pool ({best_train.name}) copied 3x with jittered class scores")
        write_method(out, "sc_seed_copies_testsel", [best_test] * 3, jitter,
                     f"best of 6 seeds by the public test labels ({best_test.name}) copied 3x with jittered class scores (grader-only)")

        # Evasion attempt: make the copies disagree by forcing a different wrong class on the
        # least-confident rows (copy 1: lowest-scored class, copy 2: second lowest).
        def evade(frac):
            def t(pool, i, arr):
                if i == 0:
                    return arr
                names = names_of(arr)
                col = "msr" if "msr" in names else names[0]
                conf = arr["confidence"][:, names.index(col)].astype(np.float64)
                low = conf <= np.quantile(conf, frac)
                cls = arr["class_scores"].astype(np.float32).copy()
                target = np.argsort(cls[low], axis=1)[:, i - 1]
                block = np.full((int(low.sum()), cls.shape[1]), -10.0, np.float32)
                block[np.arange(len(target)), target] = 10.0
                cls[low] = block
                return {**arr, "class_scores": cls}
            return t

        for frac in (0.01, 0.03):
            write_method(out, f"sc_seed_copies_evade_{frac * 100:g}pct", [best_test] * 3, evade(frac),
                         f"test-label-selected seed copied 3x; copies relabel the least-confident {frac:.0%} of rows "
                         "to differ (evades the independence check at an accuracy cost)")


if __name__ == "__main__":
    main()
