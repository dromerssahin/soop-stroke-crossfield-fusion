import numpy as np
import pytest
from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_auc_score

from src.metrics import bootstrap_metrics, calibration_metrics, decision_curve, delong_roc_test, youden_threshold


def test_delong_symmetry_and_ties():
    rng = np.random.default_rng(42)
    y = np.tile([0, 1], 120)
    a = np.round(expit(y + rng.normal(size=y.size)), 1)
    b = np.clip(a * .75 + rng.uniform(0, .25, y.size), 0, 1)
    ab, ba = delong_roc_test(y, a, b), delong_roc_test(y, b, a)
    assert ab["auc_a"] == pytest.approx(roc_auc_score(y, a))
    assert ab["auc_b"] == pytest.approx(roc_auc_score(y, b))
    assert ab["z_stat"] == pytest.approx(-ba["z_stat"])
    assert 0 < ab["p_value"] <= 1
    assert ab["p_value"] == pytest.approx(ba["p_value"])
    assert delong_roc_test(y, a, a)["p_value"] == 1


def test_frozen_threshold_and_rank_metrics():
    threshold = youden_threshold([0, 0, 1, 1], [.1, .3, .8, .9])
    y = [0, 1, 0, 1]
    p = [.5, .7, .5, .9]
    result = bootstrap_metrics(y, p, threshold, n_resamples=30)
    assert result["sensitivity"]["estimate"] == .5
    assert result["specificity"]["estimate"] == 1
    assert result["roc_auc"]["estimate"] == pytest.approx(roc_auc_score(y, p))
    assert result["average_precision"]["estimate"] == pytest.approx(average_precision_score(y, p))
    assert result["brier"]["estimate"] == pytest.approx(np.mean((np.array(y) - p) ** 2))


def test_calibration_slope_and_dca():
    p = np.repeat([.2, .5, .8], 100)
    y = np.concatenate([np.repeat([0, 1], [100-n, n]) for n in (20, 50, 80)])
    c = calibration_metrics(y, p)
    assert c["intercept"]["estimate"] == pytest.approx(0, abs=1e-5)
    assert c["slope"]["estimate"] == pytest.approx(1)
    assert c["brier"] == pytest.approx(.19)
    assert c["ece"] == pytest.approx(0)
    d = decision_curve([0, 1, 0, 1], [.2, .8, .1, .2], [.5])
    assert d["model"] == [.25]
    assert d["treat_all"] == [0]
    assert d["treat_none"] == [0]
