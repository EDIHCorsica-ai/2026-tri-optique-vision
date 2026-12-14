"""Exporte le classifieur mono-vue en ONNX **avec poids externes** (`.onnx` + `.onnx.data`).

Le graphe et les poids sont séparés : `model_single.onnx` ne contient que la structure, tous les
initialiseurs vont dans `model_single.onnx.data`. ONNX Runtime résout le chemin du fichier de
poids **relativement au dossier du `.onnx`** : les deux fichiers doivent rester côte à côte et
garder exactement ces noms, sinon le chargement échoue au démarrage de l'application.

Mêmes garde-fous que l'export à deux vues : l'écriture est refusée si le graphe ne reproduit pas
le modèle PyTorch à 1e-4 près, et la vérification est rejouée après rechargement depuis le disque
pour s'assurer que les poids externes sont bien relus.

Usage :
    python training/export_single_onnx.py sv_B_extra --tau-image 0.90 --tau-fruit 0.85
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import onnx
import pandas as pd
import onnxruntime as ort
import torch
import torch.nn as nn

from export_paired_onnx import preprocess_production
from model import build_model
from paired_data import (CLASSES4, IMAGENET_MEAN, IMAGENET_STD, ROI_MARGIN, build_image_splits,
                         load_roi_map)
from train_single import RUNS_DIR


class DeployableSingleView(nn.Module):
    """Une image en entrée, probabilités en sortie (softmax intégré au graphe)."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, image):
        return self.net(image).softmax(dim=1)


def load_run(name):
    cfg = json.loads((RUNS_DIR / name / "config.json").read_text())
    classes = CLASSES4 if cfg["n_classes"] == 4 else None
    net = build_model(cfg["arch"], len(classes), pretrained=False)
    net.load_state_dict(torch.load(RUNS_DIR / name / "best_model.pt", map_location="cpu"))
    net.eval()
    return net, cfg, classes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--tau-image", type=float, default=None)
    ap.add_argument("--tau-fruit", type=float, default=None)
    ap.add_argument("--n-check", type=int, default=64)
    a = ap.parse_args()

    net, cfg, classes = load_run(a.name)
    model = DeployableSingleView(net).eval()
    out_dir = RUNS_DIR / a.name
    onnx_path = out_dir / "model_single.onnx"
    data_name = "model_single.onnx.data"
    size = cfg["image_size"]

    res = json.loads((out_dir / "result.json").read_text())
    tau_image = a.tau_image if a.tau_image is not None else res["tau_image"]
    tau_fruit = a.tau_fruit if a.tau_fruit is not None else res["tau_fruit"]

    # --- lot de référence, calculé AVANT l'export ---------------------------------
    roi_map = load_roi_map()
    df = build_image_splits(cfg["splits_csv"], classes, extra_images=False)
    files = df[df[cfg["protocol"]] == "test"]["filename"].head(a.n_check).tolist()
    x = torch.from_numpy(np.stack([preprocess_production(f, roi_map, size, direct=True)
                                   for f in files]))
    with torch.no_grad():
        p_ref = model(x).numpy()

    # --- export, puis externalisation des poids -----------------------------------
    torch.onnx.export(
        model, (torch.randn(1, 3, size, size),), str(onnx_path),
        input_names=["image"], output_names=["probs"],
        dynamic_axes={"image": {0: "batch"}, "probs": {0: "batch"}},
        opset_version=18, do_constant_folding=True,
    )
    # `torch.onnx.export` écrit déjà lui-même un fichier de poids externes à côté du .onnx quand
    # le modèle dépasse sa propre limite. `onnx.save_model` écrit le sien en mode *append* : sans
    # le supprimer d'abord, les poids sont écrits une seconde fois et le fichier fait le double,
    # la première moitié étant des octets morts. On charge donc tout en mémoire, on efface, on
    # réécrit.
    data_path = out_dir / data_name
    m = onnx.load(str(onnx_path), load_external_data=True)
    data_path.unlink(missing_ok=True)
    # size_threshold : seuls les tenseurs au-dessus partent dans le fichier externe. Le mettre à 0
    # externalise aussi les petites constantes de forme et d'axes, que l'inférence de forme
    # d'ONNX Runtime doit lire au chargement — le modèle devient alors impossible à ouvrir
    # ("Cannot parse data from external tensors"). 1 Ko laisse ces constantes dans le graphe.
    onnx.save_model(m, str(onnx_path), save_as_external_data=True, all_tensors_to_one_file=True,
                    location=data_name, size_threshold=1024, convert_attribute=False)

    saved = onnx.load(str(onnx_path), load_external_data=False)
    utile = sum(int(kv.value) for t in saved.graph.initializer
                for kv in t.external_data if kv.key == "length")
    taille = data_path.stat().st_size
    print(f"ONNX   -> {onnx_path.name} ({onnx_path.stat().st_size/1e3:.1f} ko, graphe seul)")
    print(f"poids  -> {data_path.name} ({taille/1e6:.2f} Mo, dont {utile/1e6:.2f} Mo utiles)")
    if taille > utile * 1.05 + 4096:
        raise SystemExit(f"Export rejeté : {data_path.name} contient "
                         f"{(taille - utile)/1e6:.2f} Mo d'octets morts (écriture en double).")

    # --- vérifications -------------------------------------------------------------
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    p_onnx = sess.run(["probs"], {"image": x.numpy()})[0]
    dmax = float(np.abs(p_onnx - p_ref).max())
    print(f"\n[1] parité ONNX/PyTorch (poids externes relus) : écart max = {dmax:.2e} "
          f"({'OK' if dmax < 1e-4 else 'ÉCART ANORMAL'})")
    if dmax >= 1e-4:
        raise SystemExit("Export rejeté : le graphe ne reproduit pas le modèle PyTorch.")

    checker_ok = True
    try:
        onnx.checker.check_model(str(onnx_path), full_check=True)
    except Exception as exc:                                  # noqa: BLE001
        checker_ok = False
        print(f"[2] onnx.checker : ÉCHEC — {exc}")
    if checker_ok:
        print("[2] onnx.checker (graphe + poids externes) : OK")

    x12 = np.random.randn(12, 3, size, size).astype(np.float32)
    for _ in range(3):
        sess.run(["probs"], {"image": x12})
    t0 = time.perf_counter()
    for _ in range(20):
        sess.run(["probs"], {"image": x12})
    ms = (time.perf_counter() - t0) / 20 * 1000
    print(f"[3] latence ONNX CPU, 12 images (1 cycle machine) : {ms:.1f} ms ({ms/12:.2f} ms/image)")

    deployment = {
        "model_file": onnx_path.name,
        "weights_file": data_name,
        "note_fichiers": ("les deux fichiers doivent rester dans le même dossier et garder ces "
                          "noms : le chemin des poids est résolu relativement au .onnx"),
        "run_name": a.name,
        "classes": classes,
        "inputs": {"image": {"shape": ["batch", 3, size, size], "dtype": "float32",
                             "layout": "NCHW", "order": "RGB"}},
        "output": {"probs": {"shape": ["batch", len(classes)], "note": "softmax déjà appliqué"}},
        "decision": {
            "par_image": {"rule": "si probs[Conforme] >= tau -> Conforme ; "
                                  "sinon argmax sur les autres classes",
                          "tau": tau_image},
            "par_fruit": {"rule": "moyenne des probs des deux vues du même fruit, puis même règle",
                          "tau": tau_fruit,
                          "note": "n'exige pas que le modèle voie les deux vues ensemble, "
                                  "seulement que l'application sache les regrouper après coup"},
        },
        "preprocessing": {
            "1_roi": {"method": "anneau vert : g > r+25 et g > b+25 et g > 60 ; "
                                "centre = centroïde, rayon = distance moyenne au centroïde",
                      "green_margin": 25, "min_green_px": 50,
                      "fallback": "disque centré, rayon = 0.30 * min(h, w)"},
            "2_crop": {"box": "carré [cx±1.06r, cy±1.06r], débordement rempli en noir",
                       "margin": ROI_MARGIN},
            "3_resize": {"to": [size, size], "filter": "bilinéaire"},
            "4_scale": "pixels / 255.0",
            "5_normalize": {"mean": IMAGENET_MEAN, "std": IMAGENET_STD},
        },
        "checks": {"onnx_vs_pytorch_max_delta": dmax, "onnx_checker": checker_ok,
                   "cpu_latency_ms_12_images": ms},
        "training_config": cfg,
    }
    (out_dir / "deployment.json").write_text(json.dumps(deployment, indent=2, ensure_ascii=False))
    print(f"\ndeployment.json -> {out_dir / 'deployment.json'}")

    # --- fixture de non-régression pour le portage Rust -----------------------------
    import shutil
    from paired_data import IMAGES_DIR, detect_roi
    golden = out_dir / "golden"
    golden.mkdir(exist_ok=True)
    test_df = df[df[cfg["protocol"]] == "test"]
    sample = pd.concat([g.sample(min(len(g), 3), random_state=0)
                        for _, g in test_df.groupby("label")])
    cas = []
    for _, r in sample.iterrows():
        shutil.copy(IMAGES_DIR / r.filename, golden / r.filename)
        cx, cy, rad, n_green = detect_roi(IMAGES_DIR / r.filename)
        t = preprocess_production(r.filename, roi_map, size, direct=True)[None]
        probs = sess.run(["probs"], {"image": t})[0][0]
        dec = 0 if probs[0] >= tau_image else 1 + int(np.argmax(probs[1:]))
        cas.append({"fichier": r.filename, "vue": r.cam_position, "cam_num": int(r.cam_num),
                    "label_vrai": r.label,
                    "roi": {"cx": round(cx, 4), "cy": round(cy, 4), "radius": round(rad, 4),
                            "n_green_px": int(n_green)},
                    "tenseur": {"somme": round(float(t.sum()), 3), "min": round(float(t.min()), 4),
                                "max": round(float(t.max()), 4), "moyenne": round(float(t.mean()), 6)},
                    "probs": [round(float(v), 6) for v in probs],
                    "decision_par_image": classes[dec]})
    (golden / "golden_single.json").write_text(json.dumps({
        "classes": classes, "tau_image": tau_image, "tau_fruit": tau_fruit, "image_size": size,
        "tolerance": {"probs_abs": 1e-3, "roi_abs": 1e-3, "tenseur_somme_rel": 1e-3},
        "cas": cas}, indent=2, ensure_ascii=False))
    print(f"fixture         -> {golden} ({len(cas)} images)")


if __name__ == "__main__":
    main()
