"""Métriques et sélection de seuil, à l'échelle du fruit.

L'objectif de tri est une **précision** cible sur la classe Conforme : parmi les châtaignes
envoyées dans le lot « conforme », 95 % doivent réellement l'être. La précision d'une classe se
pilote par un **seuil de décision**, pas par l'architecture : ce module fournit la règle de
décision seuillée, la sélection du seuil sur la validation, et les intervalles de confiance qui
disent si la cible est réellement atteinte ou seulement frôlée par chance.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

CLASSES = ["Conforme", "NON Conforme", "PIETRA"]


def predict_with_threshold(probs, cls_idx=0, tau=0.0):
    """Prédit `cls_idx` si p(cls_idx) >= tau, sinon argmax sur les autres classes."""
    probs = np.asarray(probs)
    other = probs.copy()
    other[:, cls_idx] = -np.inf
    return np.where(probs[:, cls_idx] >= tau, cls_idx, other.argmax(axis=1))


def precision_recall_at(probs, y_true, cls_idx=0, tau=0.0):
    pred = predict_with_threshold(probs, cls_idx, tau)
    tp = int(((pred == cls_idx) & (y_true == cls_idx)).sum())
    fp = int(((pred == cls_idx) & (y_true != cls_idx)).sum())
    fn = int(((pred != cls_idx) & (y_true == cls_idx)).sum())
    precision = tp / (tp + fp) if tp + fp else np.nan
    recall = tp / (tp + fn) if tp + fn else np.nan
    return {"tau": float(tau), "tp": tp, "fp": fp, "fn": fn, "n_pred": tp + fp,
            "precision": precision, "recall": recall}


def wilson_ci(k, n, alpha=0.05):
    """IC de Wilson sur une proportion : plus fiable que Wald quand p est proche de 1."""
    if n == 0:
        return (np.nan, np.nan)
    z = stats.norm.ppf(1 - alpha / 2)
    p = k / n
    d = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / d
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return (max(0.0, centre - half), min(1.0, centre + half))


def select_threshold(probs, y_true, cls_idx=0, target_precision=0.95,
                     min_predictions=50, conservative=True, n_grid=1001):
    """Plus petit seuil (donc rappel maximal) atteignant la précision cible sur ce jeu.

    `conservative=True` exige que la **borne inférieure de l'IC de Wilson** dépasse la cible :
    sans cela, on sélectionne systématiquement un seuil chanceux sur la validation, et la
    précision retombe sous la cible en test (surapprentissage du seuil).
    """
    y_true = np.asarray(y_true)
    grid = np.unique(np.concatenate([[0.0], np.linspace(0, 1, n_grid), np.asarray(probs)[:, cls_idx]]))
    best = None
    for tau in np.sort(grid):
        m = precision_recall_at(probs, y_true, cls_idx, tau)
        if m["n_pred"] < min_predictions:
            continue
        ref = wilson_ci(m["tp"], m["n_pred"])[0] if conservative else m["precision"]
        if ref >= target_precision:
            best = m
            break
    return best


def precision_recall_curve(probs, y_true, cls_idx=0, n_grid=201):
    rows = []
    for tau in np.linspace(0, 1, n_grid):
        rows.append(precision_recall_at(probs, y_true, cls_idx, tau))
    return rows


def per_class_report(y_true, y_pred, classes=CLASSES):
    import pandas as pd
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rows = []
    for i, c in enumerate(classes):
        tp = int(((y_true == i) & (y_pred == i)).sum())
        fn = int(((y_true == i) & (y_pred != i)).sum())
        fp = int(((y_true != i) & (y_pred == i)).sum())
        rows.append({"classe": c, "support": tp + fn,
                     "rappel": tp / (tp + fn) if tp + fn else np.nan,
                     "précision": tp / (tp + fp) if tp + fp else np.nan})
    return pd.DataFrame(rows).set_index("classe")


def balanced_accuracy(y_true, y_pred, n_classes=3):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    recalls = [((y_pred == c) & (y_true == c)).sum() / max((y_true == c).sum(), 1)
               for c in range(n_classes)]
    return float(np.mean(recalls))


def bootstrap_ci(values_fn, n, n_boot=1000, seed=42, alpha=0.05):
    """IC percentile par rééchantillonnage des fruits (unité indépendante)."""
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    for i in range(n_boot):
        out[i] = values_fn(rng.integers(0, n, n))
    return tuple(np.percentile(out, [100 * alpha / 2, 100 * (1 - alpha / 2)]))


def mcnemar_exact(y_true, pred_a, pred_b):
    ok_a = np.asarray(pred_a) == np.asarray(y_true)
    ok_b = np.asarray(pred_b) == np.asarray(y_true)
    n01 = int((ok_a & ~ok_b).sum())
    n10 = int((~ok_a & ok_b).sum())
    p = stats.binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else np.nan
    return {"A_seul": n01, "B_seul": n10, "p_value": p}
