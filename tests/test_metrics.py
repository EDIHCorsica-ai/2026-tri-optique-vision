"""Règle de décision seuillée, sélection du seuil et intervalles de confiance."""

import numpy as np
import pytest

import paired_metrics as pm


def test_threshold_rule_is_not_argmax():
    probs = np.array([[0.90, 0.05, 0.05],
                      [0.60, 0.10, 0.30],   # Conforme est l'argmax, mais sous le seuil
                      [0.40, 0.45, 0.15]])
    assert pm.predict_with_threshold(probs, 0, 0.0).tolist() == [0, 0, 0]
    assert pm.predict_with_threshold(probs, 0, 0.8).tolist() == [0, 2, 1]


def test_precision_recall_at_threshold():
    probs = np.array([[0.9, 0.1, 0.0], [0.8, 0.2, 0.0], [0.7, 0.3, 0.0], [0.2, 0.8, 0.0]])
    y = np.array([0, 1, 0, 0])
    m = pm.precision_recall_at(probs, y, 0, 0.75)
    assert (m["tp"], m["fp"], m["fn"]) == (1, 1, 2)
    assert m["precision"] == pytest.approx(0.5) and m["recall"] == pytest.approx(1 / 3)


def test_wilson_interval():
    lo, hi = pm.wilson_ci(95, 100)
    assert lo < 0.95 < hi and hi < 1.0
    assert pm.wilson_ci(50, 50)[1] == pytest.approx(1.0)
    assert np.isnan(pm.wilson_ci(0, 0)[0])
    # Plus d'observations, intervalle plus étroit.
    assert np.diff(pm.wilson_ci(950, 1000)) < np.diff(pm.wilson_ci(95, 100))


def test_threshold_selection_is_conservative():
    rng = np.random.default_rng(0)
    n = 4000
    y = rng.integers(0, 3, n)
    # Plus p(Conforme) est haute, plus le fruit est réellement conforme.
    p0 = np.clip(np.where(y == 0, rng.beta(5, 2, n), rng.beta(2, 5, n)), 0, 1)
    rest = (1 - p0)[:, None] * np.array([0.5, 0.5])
    probs = np.column_stack([p0, rest])

    loose = pm.select_threshold(probs, y, target_precision=0.9, conservative=False)
    strict = pm.select_threshold(probs, y, target_precision=0.9, conservative=True)
    assert loose["precision"] >= 0.9
    assert pm.wilson_ci(strict["tp"], strict["n_pred"])[0] >= 0.9
    assert strict["tau"] >= loose["tau"], "exiger la borne basse de l'IC impose un seuil plus haut"
    assert pm.select_threshold(probs, y, target_precision=1.01) is None


def test_per_class_report_and_balanced_accuracy():
    y_true = [0, 0, 1, 1, 2, 2]
    y_pred = [0, 1, 1, 1, 2, 0]
    rep = pm.per_class_report(y_true, y_pred)
    assert rep.loc["Conforme", "rappel"] == pytest.approx(0.5)
    assert rep.loc["NON Conforme", "précision"] == pytest.approx(2 / 3)
    assert pm.balanced_accuracy(y_true, y_pred) == pytest.approx((0.5 + 1 + 0.5) / 3)
