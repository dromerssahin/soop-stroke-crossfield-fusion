"""Paired ROC inference, frozen-threshold metrics, calibration and net benefit."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_curve


def _inputs(y_true, y_prob):
    y, p = np.asarray(y_true), np.asarray(y_prob, dtype=float)
    if y.ndim != 1 or y.shape != p.shape or not y.size or not np.isin(y, [0, 1]).all():
        raise ValueError("Expected aligned vectors with binary outcomes.")
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Expected finite probabilities in [0, 1].")
    return y.astype(int), p


def delong_roc_test(y_true, y_prob_a, y_prob_b):
    """Fast paired DeLong test using midranks, including tied predictions."""
    y, a = _inputs(y_true, y_prob_a)
    _, b = _inputs(y_true, y_prob_b)
    positive = y == 1
    m, n = int(positive.sum()), int((~positive).sum())
    if min(m, n) < 2:
        raise ValueError("DeLong covariance requires at least two cases per class.")
    scores = np.stack((a, b))
    ranks = rankdata(scores, axis=1)
    v10 = (ranks[:, positive] - rankdata(scores[:, positive], axis=1)) / n
    v01 = 1 - (ranks[:, ~positive] - rankdata(scores[:, ~positive], axis=1)) / m
    auc_a, auc_b = v10.mean(axis=1)
    delta = auc_a - auc_b
    variance = np.var(v10[0] - v10[1], ddof=1) / m + np.var(v01[0] - v01[1], ddof=1) / n
    z = delta / np.sqrt(variance) if variance else (0. if not delta else np.copysign(np.inf, delta))
    return dict(auc_a=float(auc_a), auc_b=float(auc_b), delta_auc=float(delta),
                z_stat=float(z), p_value=float(2 * norm.sf(abs(z))))


def youden_threshold(y_true, y_prob):
    """Fit a threshold on training predictions only. Break ties toward specificity."""
    y, p = _inputs(y_true, y_prob)
    if np.unique(y).size != 2:
        raise ValueError("Youden J requires both classes.")
    fpr, tpr, thresholds = roc_curve(y, p, drop_intermediate=False)
    return float(thresholds[1 + np.argmax((tpr - fpr)[1:])])


def _divide(a, b):
    return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b != 0)


def bootstrap_metrics(y_true, y_prob, threshold, *, n_resamples=2000, seed=42):
    """Percentile CIs from class-stratified patient bootstrap samples.

    A scalar threshold is already fitted. A vector can encode pre-fitted
    fold-specific thresholds for nested OOF predictions. Neither is optimized here.
    """
    y, p = _inputs(y_true, y_prob)
    threshold = np.asarray(threshold, dtype=float)
    if (threshold.shape not in ((), p.shape) or not np.isfinite(threshold).all()
            or np.any((threshold < 0) | (threshold > 1))):
        raise ValueError("Expected fixed probabilities as thresholds.")
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    if min(len(pos), len(neg)) == 0 or n_resamples < 1:
        raise ValueError("Bootstrap requires both classes and a positive resample count.")
    rng = np.random.default_rng(seed)
    n = len(y)
    # Each row stores the observation multiplicities in one bootstrap draw.
    weights = np.zeros((n_resamples + 1, n), dtype=np.int32)
    weights[0] = 1
    draws = np.concatenate((rng.choice(pos, (n_resamples, len(pos))),
                            rng.choice(neg, (n_resamples, len(neg)))), axis=1)
    np.add.at(weights, (np.arange(1, n_resamples + 1)[:, None], draws), 1)
    ordered = np.argsort(-p, kind="stable")
    ends = np.r_[np.flatnonzero(np.diff(p[ordered])), n - 1]
    tp = np.cumsum(weights[:, ordered] * y[ordered], axis=1)[:, ends]
    fp = np.cumsum(weights[:, ordered] * (1 - y[ordered]), axis=1)[:, ends]
    tp_step = np.diff(tp, axis=1, prepend=0)
    fp_step = np.diff(fp, axis=1, prepend=0)
    pred = p >= threshold
    true_pos = weights[:, pred & (y == 1)].sum(axis=1)
    false_pos = weights[:, pred & (y == 0)].sum(axis=1)
    true_neg = len(neg) - false_pos
    false_neg = len(pos) - true_pos
    metrics = {
        "roc_auc": (fp_step * (tp - tp_step / 2)).sum(axis=1) / (len(pos) * len(neg)),
        "average_precision": (tp_step * _divide(tp, tp + fp)).sum(axis=1) / len(pos),
        "brier": (weights @ (p - y) ** 2) / n,
        "accuracy": (true_pos + true_neg) / n,
        "sensitivity": true_pos / len(pos),
        "specificity": true_neg / len(neg),
        "ppv": _divide(true_pos, true_pos + false_pos),
        "npv": _divide(true_neg, true_neg + false_neg),
        "f1": _divide(2 * true_pos, 2 * true_pos + false_pos + false_neg),
    }
    return {name: {"estimate": float(v[0]), "ci_low": float(np.quantile(v[1:], .025)),
                   "ci_high": float(np.quantile(v[1:], .975))} for name, v in metrics.items()}


def calibration_metrics(y_true, y_prob):
    """Joint unpenalized logistic recalibration and Wald 95% intervals."""
    y, p = _inputs(y_true, y_prob)
    x = np.column_stack((np.ones(len(y)), logit(np.clip(p, 1e-6, 1-1e-6))))

    def objective(coef):
        eta = x @ coef
        return np.logaddexp(0, (1 - 2*y) * eta).sum(), x.T @ (expit(eta) - y)

    params = {"intercept": None, "slope": None, "status": "non_identifiable"}
    if np.unique(y).size == 2 and np.linalg.matrix_rank(x) == 2:
        fit = minimize(objective, np.array([0., 1.]), jac=True, method="BFGS")
        q = expit(x @ fit.x)
        info = x.T @ ((q * (1 - q))[:, None] * x)
        if fit.success and np.linalg.cond(info) < 1e10 and np.max(np.abs(fit.x)) < 100:
            radius = norm.ppf(.975) * np.sqrt(np.diag(np.linalg.inv(info)))
            params["status"] = "ok"
            for name, val, rad in zip(("intercept", "slope"), fit.x, radius):
                params[name] = {"estimate": float(val), "ci_low": float(val - rad), "ci_high": float(val + rad)}
    index = np.minimum((p * 10).astype(int), 9)
    bins = []
    for i in range(10):
        mask = index == i
        bins.append({"lower": i/10, "upper": (i+1)/10, "n": int(mask.sum()),
                     "mean_probability": float(p[mask].mean()) if mask.any() else None,
                     "observed_fraction": float(y[mask].mean()) if mask.any() else None})
    ece = sum(b["n"] * abs(b["mean_probability"] - b["observed_fraction"]) for b in bins if b["n"]) / len(y)
    return {**params, "brier": float(np.mean((p - y)**2)), "ece": float(ece), "bins": bins}


def decision_curve(y_true, y_prob, thresholds=None):
    y, p = _inputs(y_true, y_prob)
    t = np.arange(5, 86) / 100 if thresholds is None else np.asarray(thresholds, dtype=float)
    if t.ndim != 1 or not np.all((0 < t) & (t < 1)):
        raise ValueError("Decision thresholds must be strictly between zero and one.")
    positive = p[:, None] >= t
    tp = np.mean(positive & (y[:, None] == 1), axis=0)
    fp = np.mean(positive & (y[:, None] == 0), axis=0)
    odds = t / (1 - t)
    return {"threshold": t.tolist(), "model": (tp-fp*odds).tolist(),
            "treat_all": (y.mean()-(1-y.mean())*odds).tolist(), "treat_none": np.zeros(len(t)).tolist()}
