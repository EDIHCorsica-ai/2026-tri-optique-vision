"""Décomposition des performances **par canal caméra** (cam_num 1..6).

En production, 6 canaux (donc 12 flux Haut/Bas) tournent en parallèle : une performance moyenne
peut masquer un canal nettement moins bon, qui deviendrait le maillon faible du tri. Ce module
recompose les prédictions sauvegardées (`probs.npz`) avec les métadonnées de `splits_paires.csv`
et ventile précision/rappel par canal.

L'ordre des lignes de `probs.npz` est celui du DataLoader d'évaluation (`shuffle=False`), donc
celui de `splits[splits[protocol] == split]` : la jointure est positionnelle et vérifiée par la
taille.

Usage : python training/per_channel_report.py <nom_run> [--tau 0.85]
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from paired_data import CLASSES, CLASSES4, load_splits
from paired_metrics import precision_recall_at, wilson_ci
from train_paired import CONFORME, RUNS_DIR


def run_frame(name, split="test"):
    """DataFrame des fruits évalués, avec probabilités et métadonnées (dont cam_num)."""
    cfg = json.loads((RUNS_DIR / name / "config.json").read_text())
    d = np.load(RUNS_DIR / name / "probs.npz")
    probs, y = d[f"{split}_probs"], d[f"{split}_y"]

    classes = CLASSES4 if cfg.get("n_classes", 3) == 4 else CLASSES
    meta = load_splits(cfg.get("splits_csv"), classes)
    meta = meta[meta[cfg["protocol"]] == split].reset_index(drop=True)
    assert len(meta) == len(y), f"{len(meta)} lignes de métadonnées vs {len(y)} prédictions"
    if not cfg.get("binary"):
        assert (meta["label_idx"].to_numpy() == y).all(), "désalignement des labels"

    out = meta.copy()
    for i in range(probs.shape[1]):
        out[f"p{i}"] = probs[:, i]
    out["y"] = y
    out["pred_argmax"] = probs.argmax(1)
    return out, cfg, probs, y, classes


def per_channel(name, tau=None, split="test", classes=None):
    df, cfg, probs, y, run_classes = run_frame(name, split)
    classes = classes or run_classes
    if tau is None:
        res = json.loads((RUNS_DIR / name / "result.json").read_text())
        tau = res["tau"]

    rows = []
    for cam, sub in df.groupby("cam_num"):
        p = probs[sub.index.to_numpy()]
        yy = y[sub.index.to_numpy()]
        m = precision_recall_at(p, yy, CONFORME, tau)
        lo, hi = wilson_ci(m["tp"], m["n_pred"])
        acc = float((p.argmax(1) == yy).mean())
        rows.append({
            "canal": cam, "fruits": len(sub),
            "acc_argmax": acc,
            f"P(Conforme) @tau={tau:.2f}": m["precision"],
            "IC95_bas": lo, "IC95_haut": hi,
            "rappel": m["recall"], "n_predits_conforme": m["n_pred"],
        })
    per_cam = pd.DataFrame(rows).set_index("canal")

    m_all = precision_recall_at(probs, y, CONFORME, tau)
    lo, hi = wilson_ci(m_all["tp"], m_all["n_pred"])
    per_cam.loc["ensemble"] = {
        "fruits": len(df), "acc_argmax": float((probs.argmax(1) == y).mean()),
        f"P(Conforme) @tau={tau:.2f}": m_all["precision"], "IC95_bas": lo, "IC95_haut": hi,
        "rappel": m_all["recall"], "n_predits_conforme": m_all["n_pred"],
    }
    return per_cam, tau


def per_channel_per_class(name, split="test", tau=None):
    """Rappel et précision de CHAQUE classe, canal par canal.

    `tau` applique la règle seuillée sur Conforme (point de fonctionnement réel de la machine) ;
    sans `tau`, c'est la décision argmax brute.
    """
    from paired_metrics import predict_with_threshold
    df, cfg, probs, y, classes = run_frame(name, split)
    pred = predict_with_threshold(probs, CONFORME, tau) if tau else probs.argmax(1)

    rows = []
    for cam, sub in df.groupby("cam_num"):
        i = sub.index.to_numpy()
        for k, c in enumerate(classes):
            tp = int(((y[i] == k) & (pred[i] == k)).sum())
            fn = int(((y[i] == k) & (pred[i] != k)).sum())
            fp = int(((y[i] != k) & (pred[i] == k)).sum())
            rows.append({"canal": cam, "classe": c, "support": tp + fn,
                         "rappel": tp / (tp + fn) if tp + fn else np.nan,
                         "précision": tp / (tp + fp) if tp + fp else np.nan})
    for k, c in enumerate(classes):
        tp = int(((y == k) & (pred == k)).sum())
        fn = int(((y == k) & (pred != k)).sum())
        fp = int(((y != k) & (pred == k)).sum())
        rows.append({"canal": "tous", "classe": c, "support": tp + fn,
                     "rappel": tp / (tp + fn) if tp + fn else np.nan,
                     "précision": tp / (tp + fp) if tp + fp else np.nan})
    out = pd.DataFrame(rows)
    return (out.pivot(index="canal", columns="classe", values=["rappel", "précision", "support"])
               .reindex(columns=classes, level=1))


def confusion(name, tau=None, split="test", classes=None):
    df, cfg, probs, y, run_classes = run_frame(name, split)
    classes = classes or run_classes
    from paired_metrics import predict_with_threshold
    pred = predict_with_threshold(probs, CONFORME, tau) if tau else probs.argmax(1)
    cm = pd.crosstab(pd.Series([classes[i] for i in y], name="vrai"),
                     pd.Series([classes[i] for i in pred], name="prédit"))
    return cm.reindex(index=classes, columns=classes, fill_value=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--tau", type=float, default=None)
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    tab, tau = per_channel(a.name, a.tau, a.split)
    print(f"=== {a.name} — {a.split}, seuil tau = {tau:.3f} ===")
    print(tab.to_string(float_format="%.3f"))
    print("\nRappel / précision par canal et par classe :")
    print(per_channel_per_class(a.name, a.split, tau).to_string(float_format="%.3f"))
    print("\nMatrice de confusion (décision seuillée) :")
    print(confusion(a.name, tau, a.split))


if __name__ == "__main__":
    main()
