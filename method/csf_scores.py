import numpy as np
from scipy.special import logsumexp, softmax


EPS = 1e-12


def _classifier_slices(weight, bias):
    if weight.shape[0] == 11:
        return weight[:10], bias[:10]
    return weight, bias


def fit_pca(features, variance=0.95):
    mu = features.mean(axis=0)
    centered = features - mu
    _, singular, vt = np.linalg.svd(centered, full_matrices=False)
    explained = singular**2
    ratio = np.cumsum(explained) / np.maximum(explained.sum(), EPS)
    k = int(np.searchsorted(ratio, variance) + 1)
    k = min(max(k, 1), vt.shape[0])
    return {"mean": mu, "components": vt[:k]}


def transform_pca(features, pca):
    centered = features - pca["mean"]
    components = pca["components"]
    return centered @ components.T @ components + pca["mean"]


def fit_geometry(train_features, train_labels, train_logits, weight, bias, reward=None):
    weight, bias = _classifier_slices(weight, bias)
    labels = np.asarray(train_labels)
    classes = np.arange(weight.shape[0])
    means = np.stack([train_features[labels == c].mean(axis=0) for c in classes])
    centered = train_features - means[labels]
    cov = centered.T @ centered / max(1, len(centered) - len(classes))
    cov = cov + np.eye(cov.shape[0]) * 1e-3
    inv_cov = np.linalg.pinv(cov)
    pca = fit_pca(train_features)
    train_conf = logsumexp(train_logits[:, : weight.shape[0]], axis=1)
    norm_train = train_features / np.maximum(np.linalg.norm(train_features, axis=1, keepdims=True), EPS)
    max_nn_bank = 10000
    if len(norm_train) > max_nn_bank:
        keep = np.linspace(0, len(norm_train) - 1, num=max_nn_bank, dtype=np.int64)
        norm_train = norm_train[keep]
        train_conf = train_conf[keep]
    return {
        "weight": weight,
        "bias": bias,
        "class_means": means,
        "global_mean": train_features.mean(axis=0),
        "inv_cov": inv_cov,
        "pca": pca,
        "nn_features": norm_train,
        "nn_base": train_conf,
        "dg_reward": reward,
    }


def classifier_logits(features, geometry):
    return features @ geometry["weight"].T + geometry["bias"]


def _cosine_to_bank(features, bank):
    a = features / np.maximum(np.linalg.norm(features, axis=1, keepdims=True), EPS)
    b = bank / np.maximum(np.linalg.norm(bank, axis=1, keepdims=True), EPS)
    return a @ b.T


def compute_scores(logits, features, geometry, prefix=""):
    original_logits = logits
    logits = logits[:, : geometry["weight"].shape[0]]
    probs = softmax(logits, axis=1)
    sorted_probs = -np.sort(-probs, axis=1)
    top_m = sorted_probs[:, : min(10, sorted_probs.shape[1])]
    gamma = 0.1
    base_energy = logsumexp(logits, axis=1)
    scores = {
        f"{prefix}msr": probs.max(axis=1),
        f"{prefix}mls": logits.max(axis=1),
        f"{prefix}energy": base_energy,
        f"{prefix}gen": -np.sum((top_m**gamma) * ((1.0 - top_m) ** gamma), axis=1),
        f"{prefix}entropy": np.sum(probs * np.log(np.maximum(probs, EPS)), axis=1),
    }
    if prefix == "" and original_logits.shape[1] == geometry["weight"].shape[0] + 1:
        full_probs = softmax(original_logits, axis=1)
        class_conf = full_probs[:, : geometry["weight"].shape[0]].max(axis=1)
        reservation = full_probs[:, -1]
        reward = geometry.get("dg_reward") or 1.0
        # Deep Gamblers accepts when o * max_k p_k(x) > p_abstain(x).
        # The signed margin is the method's native confidence score.
        scores["deep_gambler_margin"] = reward * class_conf - reservation
        # Low reservation means the model is willing to gamble on a class.
        scores["deep_gambler_reservation"] = 1.0 - reservation

    cos_weight = _cosine_to_bank(features, geometry["weight"])
    cos_means = _cosine_to_bank(features, geometry["class_means"])
    scores[f"{prefix}ctm"] = cos_weight.max(axis=1)
    scores[f"{prefix}ctmmean"] = cos_means.max(axis=1)

    diff = features[:, None, :] - geometry["class_means"][None, :, :]
    maha = np.einsum("ncd,dd,ncd->nc", diff, geometry["inv_cov"], diff)
    scores[f"{prefix}mahalanobis"] = -maha.min(axis=1)

    pred = logits.argmax(axis=1)
    weight = geometry["weight"]
    bias = geometry["bias"]
    distances = []
    for i in range(len(features)):
        m = pred[i]
        others = [c for c in range(weight.shape[0]) if c != m]
        wdiff = weight[m][None, :] - weight[others]
        bdiff = bias[m] - bias[others]
        numer = np.abs(wdiff @ features[i] + bdiff)
        denom = np.linalg.norm(wdiff, axis=1) + EPS
        distances.append(np.mean(numer / denom))
    boundary = np.asarray(distances)
    norm_from_mean = np.linalg.norm(features - geometry["global_mean"], axis=1) + EPS
    scores[f"{prefix}fdbd"] = boundary / norm_from_mean

    norm_features = features / np.maximum(np.linalg.norm(features, axis=1, keepdims=True), EPS)
    sim = norm_features @ geometry["nn_features"].T
    k = max(10, min(200, int(0.02 * sim.shape[1])))
    idx = np.argpartition(sim, -k, axis=1)[:, -k:]
    guidance = np.take_along_axis(sim, idx, axis=1) * geometry["nn_base"][idx]
    scores[f"{prefix}nnguide"] = base_energy * guidance.mean(axis=1)

    reconstructed = transform_pca(features, geometry["pca"])
    rec_error = np.linalg.norm(features - reconstructed, axis=1) / (np.linalg.norm(features, axis=1) + EPS)
    scores[f"{prefix}pca_recerror"] = -rec_error
    return scores


def compute_all_scores(logits, features, geometry):
    scores = compute_scores(logits, features, geometry)
    projected = transform_pca(features, geometry["pca"])
    projected_logits = classifier_logits(projected, geometry)
    scores.update(compute_scores(projected_logits, projected, geometry, prefix="global_proj_"))
    return scores
