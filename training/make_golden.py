"""Fixture de non-régression pour la ré-implémentation du prétraitement (application Rust).

Écrit un dossier `golden/` contenant des images brutes et, pour chacune, ce que la chaîne de
référence produit : paramètres de l'anneau vert, empreinte du tenseur d'entrée, probabilités et
décision. C'est le seul moyen fiable de vérifier qu'un portage du prétraitement est correct —
une erreur d'ordre de canaux ou de filtre de redimensionnement ne lève aucune exception, elle
coûte quelques points de précision en silence.

Usage : python training/make_golden.py c4_B_concat --tau 0.831 -n 8
"""

from __future__ import annotations

import argparse
import json
import shutil

import numpy as np
import onnxruntime as ort

from paired_data import CLASSES4, IMAGES_DIR, load_roi_map, load_splits, detect_roi
from export_paired_onnx import preprocess_production
from train_paired import RUNS_DIR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--tau", type=float, required=True)
    ap.add_argument("-n", type=int, default=8)
    a = ap.parse_args()

    out_dir = RUNS_DIR / a.name
    cfg = json.loads((out_dir / "config.json").read_text())
    size = cfg["image_size"]
    golden = out_dir / "golden"
    golden.mkdir(exist_ok=True)

    splits = load_splits(cfg["splits_csv"], CLASSES4)
    test = splits[splits[cfg["protocol"]] == "test"]
    # échantillon couvrant les 4 classes et plusieurs canaux
    import pandas as pd
    per_class = max(1, a.n // len(CLASSES4))
    sel = pd.concat([g.sample(min(len(g), per_class), random_state=0)
                     for _, g in test.groupby("label")])

    roi_map = load_roi_map()
    sess = ort.InferenceSession(str(out_dir / "model_paired.onnx"),
                                providers=["CPUExecutionProvider"])

    cases = []
    for _, r in sel.iterrows():
        tensors = {}
        rois = {}
        for side, fn in [("top", r.filename_top), ("bottom", r.filename_bottom)]:
            shutil.copy(IMAGES_DIR / fn, golden / fn)
            cx, cy, rad, n_green = detect_roi(IMAGES_DIR / fn)
            rois[side] = {"file": fn, "cx": round(cx, 4), "cy": round(cy, 4),
                          "radius": round(rad, 4), "n_green_px": int(n_green)}
            tensors[side] = preprocess_production(fn, roi_map, size, direct=True)[None]

        probs = sess.run(["probs"], {"top": tensors["top"], "bottom": tensors["bottom"]})[0][0]
        decision = 0 if probs[0] >= a.tau else 1 + int(np.argmax(probs[1:]))
        cases.append({
            "chataigne_id": r.chataigne_id,
            "cam_num": int(r.cam_num),
            "label_vrai": r.label,
            "roi": rois,
            "tenseur": {side: {"somme": round(float(t.sum()), 3),
                               "min": round(float(t.min()), 4),
                               "max": round(float(t.max()), 4),
                               "moyenne": round(float(t.mean()), 6)}
                        for side, t in tensors.items()},
            "probs": [round(float(x), 6) for x in probs],
            "decision": CLASSES4[decision],
        })

    (golden / "golden.json").write_text(json.dumps({
        "classes": CLASSES4, "tau": a.tau, "image_size": size,
        "tolerance": {"probs_abs": 1e-3, "tenseur_somme_rel": 1e-3},
        "mode_emploi": ("rejouer le prétraitement décrit dans docs/deploiement-deux-vues.md sur chaque image, "
                        "comparer les statistiques du tenseur puis les probabilités ; "
                        "un écart au-delà de la tolérance signale une erreur de portage"),
        "cas": cases,
    }, indent=2, ensure_ascii=False))
    print(f"{len(cases)} cas -> {golden}")
    for c in cases:
        print(f"  {c['chataigne_id']:<30} vrai={c['label_vrai']:<13} "
              f"décision={c['decision']:<13} p(Conforme)={c['probs'][0]:.4f}")


if __name__ == "__main__":
    main()
