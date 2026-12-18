"""Score frozen predictions and compare models with a paired group bootstrap."""

from itertools import combinations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def summarize(values):
    return {"mean": float(np.mean(values)),
            "sd": float(np.std(values, ddof=1)) if len(values) > 1 else None}


def ranked_ap(y, scores):
    """Cache rank order and tie boundaries for repeated integer-weighted AP."""
    order = np.argsort(-scores)
    ends = np.r_[np.flatnonzero(np.diff(scores[order])), len(order) - 1]
    sorted_y = y[order]

    def weighted_ap(weights):
        w = weights[order]
        total = np.cumsum(w)[ends]
        tp = np.cumsum(w * sorted_y)[ends]
        # Tied predictions enter together. Empty prefixes have zero recall.
        return float(np.dot(np.diff(tp, prepend=0), tp / np.maximum(total, 1)) / tp[-1])

    return weighted_ap


def paired_bootstrap(y, groups, scores, repeats=1000, seed=42):
    """Each replicate uses identical group multiplicities for all models and seeds."""
    unique, index = np.unique(groups, return_inverse=True)
    functions = {name: [ranked_ap(y, run) for run in runs] for name, runs in scores.items()}
    rng = np.random.default_rng(seed)
    draws = {name: [] for name in scores}
    valid = 0
    for _ in range(repeats):
        sampled = rng.integers(len(unique), size=len(unique))
        weights = np.bincount(sampled, minlength=len(unique))[index]
        if not 0 < weights @ y < weights.sum():
            continue
        valid += 1
        for name, evaluators in functions.items():
            draws[name].append(np.mean([evaluate(weights) for evaluate in evaluators]))
    intervals = {}
    for baseline, model in combinations(scores, 2):
        delta = np.subtract(draws[model], draws[baseline])
        intervals[f"{model} - {baseline}"] = (
            np.quantile(delta, [.025, .975]).tolist() if valid else None
        )
    return dict(requested=repeats, valid=valid, seed=seed, ap_delta_ci95=intervals)


def evaluate(y, groups, scores, repeats=1000):
    result = dict(n=len(y), groups=len(np.unique(groups)), resistant=int(y.sum()),
                  prevalence=float(y.mean()) if len(y) else None)
    if len(np.unique(y)) < 2:
        return dict(result, status="unevaluable")
    models = {}
    for name, runs in scores.items():
        metrics = {}
        for metric, scorer in (("ap", average_precision_score), ("auroc", roc_auc_score)):
            values = [float(scorer(y, run)) for run in runs]
            metrics[metric] = dict(summarize(values), runs=values)
        models[name] = metrics
    return dict(result, status="evaluated", models=models,
                paired=paired_bootstrap(y, groups, scores, repeats))
