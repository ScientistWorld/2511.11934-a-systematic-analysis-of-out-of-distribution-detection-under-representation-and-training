import numpy as np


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
