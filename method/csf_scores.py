"""Confidence scoring functions (CSFs) for the paper's CNN/CIFAR-10 setting.

Every CSF returns a *confidence*: higher means "accept / in-distribution".
Probability-type scores are computed in the log domain so that very confident
predictions do not saturate at 1.0 when stored as float32 (the evaluator breaks
ties against the method, so saturated scores would be penalised). Each stored
score is a strictly monotone transform of the paper's definition, so its
risk-coverage curve is unchanged:

    msr          log max_k p_k                       (MSR)
    mls          max_k logit_k                        (MLS)
    energy       T * logsumexp(logit / T)             (Energy, negated free energy)
    gen          -sum_k p_k^g (1 - p_k)^g, g = 0.1    (GEN, M = C)
    entropy      sum_k p_k log p_k                    (negative predictive entropy, PE)
    pce          log sum_k p_k^2                      (negative collision entropy, PCE)
    ren          -REN_alpha, alpha = 0.5              (Renyi entropy)
    ge           -log sum_k (k - 1) p_(k)             (Guessing entropy, GE = 1 + sum (k-1) p_(k))
    gradnorm     ||p - u||_1 * ||h||_1                (GradNorm, last-layer closed form)
    dg_reservation  -log p_abstain                    (Deep Gamblers abstention score)
    dg_margin    -log(o * max_k p_k - p_abstain mapped to o - B; returns -log B)
    ctm, ctmmean cosine to closest classifier weight / class mean
    mahalanobis  -min_c Mahalanobis distance (shared covariance)
    fdbd         mean distance to decision boundaries / ||h - mu||
    nnguide      energy * mean top-k (cos(h, h_i) * energy_i) over an ID feature bank
    pca_recerror -||h - PCA-reconstruction(h)|| / ||h||
    residual     -||residual of h outside the ViM principal subspace||
    vim          logsumexp(logits) - alpha * residual (ViM)
    neco         ||P (h - mu)|| / ||h - mu||          (NeCo-style principal-subspace ratio)

Projection filtering (paper Sec. 3.2 / App. A.4) adds the same logit / feature
scores recomputed on globally projected features (``global_proj_*``) and on
class-predicted projected features (``classpred_proj_*``).
"""

import numpy as np
from scipy.special import logsumexp


EPS = 1e-12
NUM_CLASSES = 10
_MATMUL_DEVICE = None


def set_matmul_device(device):
    """Use torch on ``device`` for the two large matrix products (NNGuide, Mahalanobis)."""
    global _MATMUL_DEVICE
    _MATMUL_DEVICE = device


def _mm(a, b):
    if _MATMUL_DEVICE is not None:
        import torch

        ta = torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float64, device=_MATMUL_DEVICE)
        tb = torch.as_tensor(np.ascontiguousarray(b), dtype=torch.float64, device=_MATMUL_DEVICE)
        return (ta @ tb).cpu().numpy()
    return a @ b


def _rownorm(x):
    return np.linalg.norm(x, axis=1)


def _unit(x):
    return x / np.maximum(_rownorm(x)[:, None], EPS)


# --------------------------------------------------------------------------- fitting


def fit_pca(features, variance=0.95, center=None):
    mu = features.mean(axis=0) if center is None else np.asarray(center, dtype=np.float64)
    centered = features - mu
    evals, evecs = np.linalg.eigh(centered.T @ centered)
    order = np.argsort(evals)[::-1]
    explained = np.clip(evals[order], 0.0, None)
    ratio = np.cumsum(explained) / max(float(explained.sum()), EPS)
    k = int(np.searchsorted(ratio, variance) + 1)
    k = min(max(k, 1), len(explained))
    return {"mean": mu, "components": evecs[:, order[:k]].T}


def pca_reconstruct(features, pca):
    centered = features - pca["mean"]
    comps = pca["components"]
    return centered @ comps.T @ comps + pca["mean"]


def fit_temperature(logits, labels):
    """Temperature scaling fitted by validation NLL on the class logits (paper App. E)."""
    logits = np.asarray(logits, dtype=np.float64)[:, :NUM_CLASSES]
    labels = np.asarray(labels)
    grid = np.exp(np.linspace(np.log(0.25), np.log(8.0), 121))

    def nll(t):
        z = logits / t
        return float(np.mean(logsumexp(z, axis=1) - z[np.arange(len(z)), labels]))

    return float(min(grid, key=nll))


def fit_geometry(train_features, train_labels, train_logits, weight, bias, reward=None, temperature=1.0, nn_bank=10000):
    """Fit every train-feature statistic the CSFs need (on non-augmented training images)."""
    feats = np.asarray(train_features, dtype=np.float64)
    labels = np.asarray(train_labels)
    w = np.asarray(weight, dtype=np.float64)[:NUM_CLASSES]
    b = np.asarray(bias, dtype=np.float64)[:NUM_CLASSES]
    classes = np.arange(NUM_CLASSES)
    means = np.stack([feats[labels == c].mean(axis=0) for c in classes])
    centered = feats - means[labels]
    cov = centered.T @ centered / max(1, len(centered) - NUM_CLASSES)
    cov = cov + np.eye(cov.shape[0]) * 1e-3
    inv_cov = np.linalg.pinv(cov)
    global_mean = feats.mean(axis=0)
    pca = fit_pca(feats)
    class_pca = [fit_pca(feats[labels == c]) for c in classes]

    # ViM: principal subspace around the origin u = -pinv(W) b.
    vim_origin = -np.linalg.pinv(w) @ b
    vim_pca = fit_pca(feats, center=vim_origin)
    vim_resid = _rownorm((feats - vim_origin) - (feats - vim_origin) @ vim_pca["components"].T @ vim_pca["components"])
    train_class_logits = np.asarray(train_logits, dtype=np.float64)[:, :NUM_CLASSES]
    vim_alpha = float(train_class_logits.max(axis=1).mean() / max(vim_resid.mean(), EPS))

    keep = np.linspace(0, len(feats) - 1, num=min(nn_bank, len(feats)), dtype=np.int64)
    bank = _unit(feats[keep])
    bank_energy = temperature * logsumexp(train_class_logits[keep] / temperature, axis=1)

    wdiff = np.linalg.norm(w[:, None, :] - w[None, :, :], axis=2)
    return {
        "weight": w,
        "bias": b,
        "temperature": float(temperature),
        "class_means": means,
        "global_mean": global_mean,
        "inv_cov": inv_cov,
        "means_inv_cov_means": np.einsum("cd,de,ce->c", means, inv_cov, means),
        "pca": pca,
        "class_pca": class_pca,
        "vim_origin": vim_origin,
        "vim_components": vim_pca["components"],
        "vim_alpha": vim_alpha,
        "nn_bank": bank,
        "nn_bank_energy": bank_energy,
        "weight_dist": wdiff,
        "dg_reward": reward,
    }


# --------------------------------------------------------------------------- scores


def _probability_scores(class_logits, temperature, features):
    """Probability/logit CSFs computed in the log domain (no float saturation)."""
    z = class_logits / temperature
    order = np.argsort(-z, axis=1, kind="stable")
    zs = np.take_along_axis(z, order, axis=1)
    rest = np.exp(zs[:, 1:] - zs[:, :1])
    s = rest.sum(axis=1)  # sum_{k != top} p_k / p_top
    log1ps = np.log1p(s)
    logp_sorted = zs - zs[:, :1] - log1ps[:, None]
    p_sorted = np.exp(logp_sorted)
    one_minus = 1.0 - p_sorted
    one_minus[:, 0] = s / (1.0 + s)  # accurate 1 - p_max
    g = 0.1
    k = class_logits.shape[1]
    scores = {
        "msr": -log1ps,
        "mls": class_logits.max(axis=1),
        "energy": temperature * (zs[:, 0] + log1ps),
        "gen": -np.sum(np.exp(g * logp_sorted) * np.power(np.maximum(one_minus, 0.0), g), axis=1),
        "entropy": np.sum(p_sorted * logp_sorted, axis=1),
        "pce": logsumexp(2.0 * logp_sorted, axis=1),
        "ren": -logsumexp(0.5 * logp_sorted, axis=1) / 0.5,
        "ge": -logsumexp(logp_sorted[:, 1:] + np.log(np.arange(1, k))[None, :], axis=1),
    }
    p = np.exp(z - logsumexp(z, axis=1, keepdims=True))
    scores["gradnorm"] = np.abs(p - 1.0 / k).sum(axis=1) * np.abs(features).sum(axis=1)
    return scores


def _deep_gambler_scores(full_logits, reward):
    k = NUM_CLASSES
    lse = logsumexp(full_logits, axis=1)
    logp = full_logits - lse[:, None]
    log_pabs = logp[:, k]
    cls = logp[:, :k].copy()
    top = cls.argmax(axis=1)
    cls[np.arange(len(cls)), top] = -np.inf
    o = float(reward)
    # o * p_max - p_abs = o - B with B = o * sum_{k != top} p_k + (o + 1) * p_abs.
    terms = np.concatenate([np.log(o) + cls, (np.log(o + 1.0) + log_pabs)[:, None]], axis=1)
    log_b = logsumexp(terms, axis=1)
    return {"dg_reservation": -log_pabs, "dg_margin": -log_b}


def _feature_scores(class_logits, features, geom, energy):
    scores = {}
    fn = _unit(features)
    scores["ctm"] = (fn @ _unit(geom["weight"]).T).max(axis=1)
    scores["ctmmean"] = (fn @ _unit(geom["class_means"]).T).max(axis=1)

    a = _mm(features, geom["inv_cov"])
    quad = np.sum(a * features, axis=1)
    cross = a @ geom["class_means"].T
    maha = quad[:, None] - 2.0 * cross + geom["means_inv_cov_means"][None, :]
    scores["mahalanobis"] = -maha.min(axis=1)

    pred = class_logits.argmax(axis=1)
    rows = np.arange(len(pred))
    diffs = np.abs(class_logits[rows, pred][:, None] - class_logits)
    denom = geom["weight_dist"][pred]
    ratio = diffs / np.maximum(denom, EPS)
    ratio[rows, pred] = 0.0
    boundary = ratio.sum(axis=1) / (class_logits.shape[1] - 1)
    scores["fdbd"] = boundary / (_rownorm(features - geom["global_mean"]) + EPS)

    sim = _mm(fn, geom["nn_bank"].T)
    kk = max(10, min(200, int(0.02 * sim.shape[1])))
    idx = np.argpartition(sim, -kk, axis=1)[:, -kk:]
    guidance = np.take_along_axis(sim, idx, axis=1) * geom["nn_bank_energy"][idx]
    scores["nnguide"] = energy * guidance.mean(axis=1)
    return scores


def _subspace_scores(class_logits, features, geom):
    recon = pca_reconstruct(features, geom["pca"])
    scores = {"pca_recerror": -_rownorm(features - recon) / (_rownorm(features) + EPS)}
    shifted = features - geom["vim_origin"]
    comps = geom["vim_components"]
    resid = _rownorm(shifted - shifted @ comps.T @ comps)
    scores["residual"] = -resid
    scores["vim"] = logsumexp(class_logits, axis=1) - geom["vim_alpha"] * resid
    centered = features - geom["pca"]["mean"]
    proj = centered @ geom["pca"]["components"].T
    scores["neco"] = _rownorm(proj) / (_rownorm(centered) + EPS)
    return scores


def _scores_on(class_logits, features, geom, prefix, full_logits=None, subspace=False):
    prob = _probability_scores(class_logits, geom["temperature"], features)
    out = dict(prob)
    out.update(_feature_scores(class_logits, features, geom, prob["energy"]))
    if subspace:
        out.update(_subspace_scores(class_logits, features, geom))
    if full_logits is not None and full_logits.shape[1] == NUM_CLASSES + 1 and geom.get("dg_reward"):
        out.update(_deep_gambler_scores(full_logits, geom["dg_reward"]))
    return {prefix + k: v for k, v in out.items()}


def _class_logits(features, geom):
    return features @ geom["weight"].T + geom["bias"]


def compute_all_scores(logits, features, geom, chunk=4096):
    """All CSFs (base, global projection, class-predicted projection) for a batch of samples."""
    logits = np.asarray(logits, dtype=np.float64)
    features = np.asarray(features, dtype=np.float64)
    parts = {}
    for start in range(0, len(logits), chunk):
        full = logits[start : start + chunk]
        feats = features[start : start + chunk]
        cls = full[:, :NUM_CLASSES]
        out = _scores_on(cls, feats, geom, "", full_logits=full, subspace=True)

        global_feats = pca_reconstruct(feats, geom["pca"])
        out.update(_scores_on(_class_logits(global_feats, geom), global_feats, geom, "global_proj_"))

        pred = cls.argmax(axis=1)
        cp_feats = np.empty_like(feats)
        for c in range(NUM_CLASSES):
            sel = pred == c
            if sel.any():
                cp_feats[sel] = pca_reconstruct(feats[sel], geom["class_pca"][c])
        out.update(_scores_on(_class_logits(cp_feats, geom), cp_feats, geom, "classpred_proj_"))
        for key, value in out.items():
            parts.setdefault(key, []).append(np.asarray(value, dtype=np.float64))
    return {key: np.concatenate(values) for key, values in parts.items()}


def pack_scores(scores):
    names = sorted(scores)
    values = np.stack([np.asarray(scores[name], dtype=np.float64) for name in names], axis=1)
    return np.asarray(names, dtype="<U64"), values.astype(np.float32)


# --------------------------------------------------------------------------- method-side validation metric


def augrc_pessimistic(failures, confidence):
    """AUGRC (x1000) with ties broken against the scorer; used for validation tuning only."""
    f = np.asarray(failures, dtype=np.float64)
    c = np.asarray(confidence, dtype=np.float64)
    order = np.lexsort((-f, -c))
    return float(np.mean(np.cumsum(f[order]) / len(f)) * 1000.0)
