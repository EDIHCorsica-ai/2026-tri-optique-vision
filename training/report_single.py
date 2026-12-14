"""Décomposition par canal caméra du classifieur mono-vue, aux deux niveaux de décision.

Usage : python training/report_single.py sv_B_extra
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from paired_metrics import precision_recall_at, wilson_ci
from train_single import CONFORME, RUNS_DIR


def tables(name):
    out = RUNS_DIR / name
    res = json.loads((out / "result.json").read_text())
    d = np.load(out / "probs.npz")
    frame = pd.read_csv(out / "test_frame.csv")

    rows_img, rows_fruit = [], []
    probs, y = d["test_probs"], d["test_y"]
    tau_i, tau_f = res["tau_image"], res["tau_fruit"]

    for cam, sub in frame.groupby("cam_num"):
        i = sub.index.to_numpy()
        m = precision_recall_at(probs[i], y[i], CONFORME, tau_i)
        lo, hi = wilson_ci(m["tp"], m["n_pred"])
        rows_img.append({"canal": cam, "images": len(i),
                         "acc": float((probs[i].argmax(1) == y[i]).mean()),
                         "P(Conforme)": m["precision"], "IC_bas": lo, "rappel": m["recall"]})

    # niveau fruit : on regroupe les deux vues (les images `extra` n'ont pas de jumelle)
    f = frame[~frame["extra"]].copy()
    f["_i"] = frame.index[~frame["extra"]]
    g = f.groupby("chataigne_id")
    keep = [k for k, v in g.groups.items() if len(v) == 2]
    f = f[f["chataigne_id"].isin(keep)]
    order = f.groupby("chataigne_id")["_i"].apply(list)
    idx = np.array(order.tolist())
    fprobs, fy = probs[idx].mean(axis=1), y[idx[:, 0]]
    fcam = f.groupby("chataigne_id")["cam_num"].first().to_numpy()

    for cam in sorted(set(fcam)):
        i = np.where(fcam == cam)[0]
        m = precision_recall_at(fprobs[i], fy[i], CONFORME, tau_f)
        lo, hi = wilson_ci(m["tp"], m["n_pred"])
        rows_fruit.append({"canal": cam, "fruits": len(i),
                           "acc": float((fprobs[i].argmax(1) == fy[i]).mean()),
                           "P(Conforme)": m["precision"], "IC_bas": lo, "rappel": m["recall"]})

    for rows, probs_, y_, tau, key in [(rows_img, probs, y, tau_i, "images"),
                                       (rows_fruit, fprobs, fy, tau_f, "fruits")]:
        m = precision_recall_at(probs_, y_, CONFORME, tau)
        lo, hi = wilson_ci(m["tp"], m["n_pred"])
        rows.append({"canal": "tous", key: len(y_),
                     "acc": float((probs_.argmax(1) == y_).mean()),
                     "P(Conforme)": m["precision"], "IC_bas": lo, "rappel": m["recall"]})

    return (pd.DataFrame(rows_img).set_index("canal"), tau_i,
            pd.DataFrame(rows_fruit).set_index("canal"), tau_f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    a = ap.parse_args()
    ti, tau_i, tf, tau_f = tables(a.name)
    print(f"=== {a.name} — décision PAR IMAGE (aucun appariement), tau = {tau_i:.3f} ===")
    print(ti.to_string(float_format="%.3f"))
    print(f"\n=== {a.name} — décision PAR FRUIT (moyenne des 2 vues), tau = {tau_f:.3f} ===")
    print(tf.to_string(float_format="%.3f"))


if __name__ == "__main__":
    main()
