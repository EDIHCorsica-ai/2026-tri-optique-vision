"""Calcule un descripteur visuel par image et le met en cache dans
`chataignes_features.csv` (à la racine du dépôt).

Le descripteur retenu est la **surface occupée par la châtaigne** dans
l'opercule : c'est le seul signal qui s'est montré exploitable pour apparier
Haut/Bas (une grosse châtaigne est grosse vue des deux côtés). Position et
couleur ont été testées et dégradent le résultat — logique, les deux caméras
voient des faces opposées.

Méthode : détection de l'anneau vert (ROI) pour recaler le disque utile, puis
segmentation des pixels clairs à l'intérieur.

Usage :
    python labeling_tool/extract_features.py [--force]

Le calcul prend quelques minutes sur l'ensemble du dataset ; les images déjà
présentes dans le cache ne sont pas recalculées (sauf avec `--force`).
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import chataigne_matching as cm  # noqa: E402

FEATURES_CSV = os.path.join(cm.ROOT, "chataignes_features.csv")

LUM_THRESHOLD = 85.0  # au-dessus : pixel considéré comme "châtaigne"
GREEN_MARGIN = 25.0   # G doit dépasser R et B d'autant pour être l'anneau vert


def image_area(path):
    """Fraction du disque utile occupée par la châtaigne, dans [0, 1]."""
    a = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)
    h, w, _ = a.shape
    r, g, b = a[:, :, 0], a[:, :, 1], a[:, :, 2]

    green = (g > r + GREEN_MARGIN) & (g > b + GREEN_MARGIN) & (g > 60)
    ys, xs = np.nonzero(green)
    if len(xs) < 50:  # anneau non détecté : disque central par défaut
        cy, cx, rad = h / 2, w / 2, min(h, w) * 0.30
    else:
        cx, cy = xs.mean(), ys.mean()
        rad = np.sqrt((xs - cx) ** 2 + (ys - cy) ** 2).mean()

    yy, xx = np.mgrid[0:h, 0:w]
    inner = ((yy - cy) ** 2 + (xx - cx) ** 2) <= (rad * 0.90) ** 2
    lum = a.mean(axis=2)
    obj = inner & (lum > LUM_THRESHOLD) & ~green
    return float(obj.sum() / max(1, inner.sum()))


def load_features():
    """dict filename -> area, ou {} si le cache n'existe pas."""
    if not os.path.exists(FEATURES_CSV):
        return {}
    df = pd.read_csv(FEATURES_CSV)
    return dict(zip(df["filename"], df["area"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="recalcule tout, ignore le cache")
    args = parser.parse_args()

    samples = cm.load_samples_index()
    cache = {} if args.force else load_features()
    todo = [f for f in samples["filename"] if f not in cache]

    print(f"{len(samples)} images au total, {len(cache)} déjà en cache, {len(todo)} à calculer.")
    for i, fn in enumerate(todo, start=1):
        path = os.path.join(cm.IMAGES_DIR, fn)
        if not os.path.exists(path):
            continue
        cache[fn] = image_area(path)
        if i % 2000 == 0:
            print(f"  {i}/{len(todo)}...", flush=True)

    out = pd.DataFrame({"filename": list(cache.keys()), "area": list(cache.values())})
    out = out.sort_values("filename").reset_index(drop=True)
    out.to_csv(FEATURES_CSV, index=False)
    print(f"Écrit {len(out)} lignes dans {FEATURES_CSV}")


if __name__ == "__main__":
    main()
