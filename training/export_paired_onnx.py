"""Exporte le modèle à deux vues en ONNX pour l'application de tri (Rust), et vérifie que ce
qui sortira côté production correspond bien à ce qui a été mesuré côté recherche.

Trois vérifications, parce que chacune est une source classique d'écart silencieux entre
l'entraînement et la machine :

1. **Parité ONNX / PyTorch** — mêmes probabilités à 1e-4 près sur de vraies images.
2. **Parité de la chaîne de redimensionnement** — à l'entraînement, les vignettes ont été mises
   en cache en 256 px puis redimensionnées en 176 ; en production, l'application recadrera et
   redimensionnera en une seule fois. Ce double rééchantillonnage n'est pas neutre : on mesure
   l'écart de probabilité et le taux de décisions changées.
3. **Latence CPU** pour un cycle machine complet (6 fruits = 12 images).

Écrit à côté du modèle un `deployment.json` qui contient TOUT ce dont l'application a besoin :
géométrie d'entrée, constantes de normalisation, ordre des classes, seuil de décision.

Usage :
    python training/export_paired_onnx.py c4_B_concat --tau 0.772
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import onnx
import torch
import torch.nn as nn
from PIL import Image

from paired_data import (CLASSES, CLASSES4, CROP_SIZE, IMAGENET_MEAN, IMAGENET_STD, IMAGES_DIR,
                         ROI_MARGIN, crop_roi_image, load_roi_map, load_splits)
from paired_model import TwoViewNet
from train_paired import RUNS_DIR


class DeployableTwoView(nn.Module):
    """Interface de production : deux images séparées en entrée, probabilités en sortie.

    Le masque de vue disparaît (les deux caméras voient toujours le fruit sur la machine) et le
    softmax est intégré au graphe, pour que l'application n'ait qu'un seuil à appliquer et aucune
    arithmétique à refaire.
    """

    def __init__(self, net: TwoViewNet):
        super().__init__()
        self.net = net

    def forward(self, top, bottom):
        x = torch.stack([top, bottom], dim=1)
        return self.net(x, x.new_ones(x.size(0), 2)).softmax(dim=1)


def load_run(name):
    cfg = json.loads((RUNS_DIR / name / "config.json").read_text())
    classes = CLASSES4 if cfg.get("n_classes", 3) == 4 else CLASSES
    net = TwoViewNet(cfg["arch"], len(classes), cfg["fusion"], cfg["shared"],
                     pretrained=False, dropout=cfg["dropout"])
    net.load_state_dict(torch.load(RUNS_DIR / name / "best_model.pt", map_location="cpu"))
    net.eval()
    return net, cfg, classes


def preprocess_production(filename, roi_map, size, direct=True):
    """Chaîne telle que l'appliquera l'application : recadrage ROI puis redimensionnement.

    `direct=False` reproduit la chaîne d'entraînement (passage par une vignette 256 px).
    """
    im = crop_roi_image(IMAGES_DIR / filename, roi_map[filename], ROI_MARGIN)
    if not direct:
        im = im.resize((CROP_SIZE, CROP_SIZE), Image.BILINEAR)
    im = im.resize((size, size), Image.BILINEAR)
    a = np.asarray(im, dtype=np.float32) / 255.0
    a = (a - np.array(IMAGENET_MEAN, dtype=np.float32)) / np.array(IMAGENET_STD, dtype=np.float32)
    return np.transpose(a, (2, 0, 1))


def sample_batch(cfg, roi_map, n=64, direct=True):
    splits = load_splits(cfg.get("splits_csv"),
                         CLASSES4 if cfg.get("n_classes", 3) == 4 else CLASSES)
    sub = splits[splits[cfg["protocol"]] == "test"].head(n)
    size = cfg["image_size"]
    top = np.stack([preprocess_production(f, roi_map, size, direct) for f in sub.filename_top])
    bot = np.stack([preprocess_production(f, roi_map, size, direct) for f in sub.filename_bottom])
    return torch.from_numpy(top), torch.from_numpy(bot), sub


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--tau", type=float, default=None)
    ap.add_argument("--n-check", type=int, default=64)
    a = ap.parse_args()

    net, cfg, classes = load_run(a.name)
    model = DeployableTwoView(net).eval()
    out_dir = RUNS_DIR / a.name
    onnx_path = out_dir / "model_paired.onnx"
    size = cfg["image_size"]

    tau = a.tau
    if tau is None:
        tau = json.loads((out_dir / "result.json").read_text())["tau"]

    # Deux tenseurs distincts : passer le même objet deux fois peut faire dédupliquer les
    # entrées par l'exporteur. Opset 18 : en demander 17 déclenche une conversion de version qui
    # échoue silencieusement sur ce graphe et a déjà produit un fichier numériquement faux.
    torch.onnx.export(
        model, (torch.randn(1, 3, size, size), torch.randn(1, 3, size, size)), str(onnx_path),
        input_names=["top", "bottom"], output_names=["probs"],
        dynamic_axes={"top": {0: "batch"}, "bottom": {0: "batch"}, "probs": {0: "batch"}},
        opset_version=18, do_constant_folding=True,
    )
    # torch.onnx.export sort les poids dans un fichier externe quand le modèle dépasse sa limite
    # interne : le .onnx seul ne suffit alors pas à charger le modèle. On le dit explicitement, et
    # on vérifie que le fichier de poids ne contient pas d'octets morts.
    data_path = onnx_path.with_suffix(".onnx.data")
    print(f"ONNX -> {onnx_path.name} ({onnx_path.stat().st_size/1e3:.0f} ko)")
    if data_path.exists():
        saved = onnx.load(str(onnx_path), load_external_data=False)
        utile = sum(int(kv.value) for t in saved.graph.initializer
                    for kv in t.external_data if kv.key == "length")
        taille = data_path.stat().st_size
        print(f"poids -> {data_path.name} ({taille/1e6:.2f} Mo, dont {utile/1e6:.2f} Mo utiles) "
              f"— INDISSOCIABLE du .onnx, même dossier, même nom")
        if taille > utile * 1.05 + 4096:
            raise SystemExit(f"Export rejeté : {data_path.name} contient "
                             f"{(taille - utile)/1e6:.2f} Mo d'octets morts.")

    roi_map = load_roi_map()
    top_d, bot_d, sub = sample_batch(cfg, roi_map, a.n_check, direct=True)
    top_c, bot_c, _ = sample_batch(cfg, roi_map, a.n_check, direct=False)

    with torch.no_grad():
        p_torch_direct = model(top_d, bot_d).numpy()
        p_torch_cache = model(top_c, bot_c).numpy()

    # 1. parité ONNX / PyTorch
    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    p_onnx = sess.run(["probs"], {"top": top_d.numpy(), "bottom": bot_d.numpy()})[0]
    dmax = float(np.abs(p_onnx - p_torch_direct).max())
    print(f"\n[1] parité ONNX/PyTorch : écart max de probabilité = {dmax:.2e} "
          f"({'OK' if dmax < 1e-4 else 'ÉCART ANORMAL'})")
    if dmax >= 1e-4:
        raise SystemExit("Export ONNX rejeté : le graphe ne reproduit pas le modèle PyTorch. "
                         "Ne pas livrer ce fichier.")

    # le modèle ONNX doit dépendre des DEUX vues (garde-fou contre une entrée dédupliquée)
    p_zero_bottom = sess.run(["probs"], {"top": top_d.numpy(),
                                         "bottom": np.zeros_like(bot_d.numpy())})[0]
    if float(np.abs(p_zero_bottom - p_onnx).max()) < 1e-3:
        raise SystemExit("Export ONNX rejeté : la sortie ne dépend pas de la vue du dessous.")

    # 2. parité de la chaîne de redimensionnement
    dchain = float(np.abs(p_torch_direct - p_torch_cache).max())
    dec_direct = np.where(p_torch_direct[:, 0] >= tau, 0, np.argmax(p_torch_direct[:, 1:], 1) + 1)
    dec_cache = np.where(p_torch_cache[:, 0] >= tau, 0, np.argmax(p_torch_cache[:, 1:], 1) + 1)
    changed = int((dec_direct != dec_cache).sum())
    print(f"[2] recadrage direct vs chaîne d'entraînement (256 px) : écart max de probabilité "
          f"= {dchain:.3f}, décisions changées = {changed}/{len(dec_direct)}")

    # 3. latence CPU d'un cycle machine
    x6 = np.random.randn(6, 3, size, size).astype(np.float32)
    for _ in range(3):
        sess.run(["probs"], {"top": x6, "bottom": x6})
    t0 = time.perf_counter()
    for _ in range(20):
        sess.run(["probs"], {"top": x6, "bottom": x6})
    ms = (time.perf_counter() - t0) / 20 * 1000
    print(f"[3] latence ONNX CPU, 6 fruits (12 images) : {ms:.1f} ms ({ms/6:.1f} ms/fruit)")

    deployment = {
        "model_file": onnx_path.name,
        "run_name": a.name,
        "classes": classes,
        "decision": {
            "rule": "si probs[Conforme] >= tau -> Conforme ; sinon argmax sur les autres classes",
            "tau": tau,
            "target_precision_conforme": cfg.get("target_precision", 0.95),
        },
        "inputs": {
            "top": {"shape": ["batch", 3, size, size], "dtype": "float32", "layout": "NCHW", "order": "RGB"},
            "bottom": {"shape": ["batch", 3, size, size], "dtype": "float32", "layout": "NCHW", "order": "RGB"},
        },
        "output": {"probs": {"shape": ["batch", len(classes)], "note": "softmax déjà appliqué"}},
        "preprocessing": {
            "1_roi": {"method": "anneau vert : pixels avec G > R+25 et G > B+25 et G > 60 ; "
                                "centre = centroïde, rayon = distance moyenne au centroïde",
                      "green_margin": 25, "min_green_px": 50,
                      "fallback": "disque centré, rayon = 0.30 * min(h, w)"},
            "2_crop": {"box": "carré [cx - r*1.06, cy - r*1.06, cx + r*1.06, cy + r*1.06], "
                              "débordement rempli en noir", "margin": ROI_MARGIN},
            "3_resize": {"to": [size, size], "filter": "bilinéaire"},
            "4_scale": "pixels / 255.0",
            "5_normalize": {"mean": IMAGENET_MEAN, "std": IMAGENET_STD},
        },
        "pairing": "les deux entrées doivent être les frames T et B du MÊME instant "
                   "(même déclenchement caméra) : le modèle a été entraîné sur des paires synchrones",
        "checks": {"onnx_vs_pytorch_max_delta": dmax,
                   "direct_vs_training_resize_max_delta": dchain,
                   "decisions_changed": f"{changed}/{len(dec_direct)}",
                   "cpu_latency_ms_6_fruits": ms},
        "training_config": cfg,
    }
    (out_dir / "deployment.json").write_text(json.dumps(deployment, indent=2, ensure_ascii=False))
    print(f"\ndeployment.json -> {out_dir / 'deployment.json'}")


if __name__ == "__main__":
    main()
