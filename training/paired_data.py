"""Données à l'échelle du fruit : deux vues (Haut/Bas) liées par `chataigne_id`.

- lecture des tables produites par `build_pairs.py` / `build_pairs4.py` (`splits_paires.csv`,
  `splits_paires4.csv`) et du cache des anneaux verts (`chataignes_roi.csv`, complété à la volée) ;
- cache disque des vignettes recadrées sur l'anneau vert (ROI), pour que la grille
  d'entraînement ne repaie pas le décodage d'images 720x480 à chaque epoch ;
- `PairedChestnutDataset` / `make_loaders`.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

ROOT = Path(__file__).resolve().parent.parent
IMAGES_DIR = ROOT / "images"
CROPS_DIR = ROOT / "images_roi"          # cache des vignettes ROI (non versionné)
PAIRS_CSV = ROOT / "training" / "chataignes_paires.csv"
SPLITS_CSV = ROOT / "training" / "splits_paires.csv"
SPLITS4_CSV = ROOT / "training" / "splits_paires4.csv"   # variante 4 classes (avec Vide)
ROI_CSV = ROOT / "chataignes_roi.csv"

CLASSES = ["Conforme", "NON Conforme", "PIETRA"]
CLASSES4 = ["Conforme", "NON Conforme", "PIETRA", "Vide"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

CROP_SIZE = 256          # taille du cache ROI ; l'entraînement en tire des crops 224
ROI_MARGIN = 1.06        # marge autour de l'anneau vert


def load_splits(splits_csv=None, classes=None) -> pd.DataFrame:
    """`splits_csv` : nom de fichier dans training/ (défaut : la table 3 classes)."""
    path = SPLITS_CSV if splits_csv is None else (ROOT / "training" / splits_csv)
    classes = classes or CLASSES
    df = pd.read_csv(path)
    df["label_idx"] = df["label"].map({c: i for i, c in enumerate(classes)})
    assert df["label_idx"].notna().all(), f"labels hors de {classes}"
    return df


GREEN_MARGIN, MIN_GREEN_PX = 25.0, 50


def detect_roi(path):
    """(cx, cy, rayon, n_pixels_verts) de l'anneau vert ; repli sur un disque central.

    Même détection que `labeling_tool/extract_features.py`, pour que le recadrage reste cohérent
    avec les surfaces qui ont servi à l'appariement.
    """
    with Image.open(path) as im:
        a = np.asarray(im.convert("RGB"), dtype=np.int16)
    h, w, _ = a.shape
    r, g, b = a[:, :, 0], a[:, :, 1], a[:, :, 2]
    green = (g > r + GREEN_MARGIN) & (g > b + GREEN_MARGIN) & (g > 60)
    ys, xs = np.nonzero(green)
    if len(xs) < MIN_GREEN_PX:
        return w / 2, h / 2, min(h, w) * 0.30, len(xs)
    cx, cy = xs.mean(), ys.mean()
    return cx, cy, float(np.sqrt((xs - cx) ** 2 + (ys - cy) ** 2).mean()), len(xs)


def ensure_roi_cache(filenames, cache_path=ROI_CSV, workers=8):
    """Complète `chataignes_roi.csv` pour les images qui n'y sont pas encore."""
    cols = ["filename", "cx", "cy", "radius", "n_green"]
    cache = pd.read_csv(cache_path) if cache_path.exists() else pd.DataFrame(columns=cols)
    todo = sorted(set(filenames) - set(cache["filename"]))
    if todo:
        print(f"[roi] {len(todo)} ROI à détecter", flush=True)
        with ThreadPoolExecutor(max_workers=workers) as ex:
            vals = list(ex.map(lambda f: detect_roi(IMAGES_DIR / f), todo))
        new = pd.DataFrame(vals, columns=["cx", "cy", "radius", "n_green"]).assign(filename=todo)
        cache = pd.concat([cache, new[cols]], ignore_index=True)
        cache.sort_values("filename").to_csv(cache_path, index=False)
    return cache


def load_roi_map() -> dict:
    roi = pd.read_csv(ROI_CSV).set_index("filename")
    return {f: (float(r.cx), float(r.cy), float(r.radius)) for f, r in roi.iterrows()}


def crop_roi_image(path, roi, margin=ROI_MARGIN):
    im = Image.open(path).convert("RGB")
    cx, cy, rad = roi
    rad *= margin
    return im.crop((int(cx - rad), int(cy - rad), int(cx + rad), int(cy + rad)))


def build_crop_cache(filenames, roi_map, out_dir=CROPS_DIR, size=CROP_SIZE, workers=8):
    """Écrit une vignette ROI carrée `size x size` par image. Incrémental."""
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [f for f in filenames if not (out_dir / f).exists()]
    if not todo:
        return out_dir

    def one(fn):
        im = crop_roi_image(IMAGES_DIR / fn, roi_map[fn]).resize((size, size), Image.BILINEAR)
        im.save(out_dir / fn, quality=95)

    print(f"[crops] {len(todo)} vignettes à générer dans {out_dir}", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(one, todo))
    print("[crops] terminé", flush=True)
    return out_dir


def build_image_splits(splits_csv="splits_paires4.csv", classes=None, extra_images=False):
    """Éclate la table « une ligne par fruit » en « une ligne par image ».

    Les deux vues d'un fruit héritent du même sous-ensemble, donc l'éclatement ne crée aucune
    fuite : les jeux de test restent exactement les mêmes qu'en deux vues, ce qui rend la
    comparaison apparié / non apparié exacte.

    `extra_images=True` ajoute **à l'entraînement seulement** toutes les images de
    `labels_principal.csv` qui n'appartiennent à aucun fruit de validation ou de test : c'est le
    vrai bénéfice de l'abandon de l'appariement (on n'est plus limité aux fruits vus des deux
    côtés). Les jeux de validation et de test ne bougent pas, la comparaison reste valide.
    """
    classes = classes or CLASSES4
    pairs = load_splits(splits_csv, classes)
    protocols = [c for c in pairs.columns
                 if c.startswith(("A1", "A2", "B_", "C_"))]
    frames = []
    for side, col in [("T", "filename_top"), ("B", "filename_bottom")]:
        f = pairs[["chataigne_id", "label", "label_idx", "run_id", "year", "cam_num", *protocols]].copy()
        f["filename"] = pairs[col].values
        f["cam_position"] = side
        f["extra"] = False
        frames.append(f)
    df = pd.concat(frames, ignore_index=True)

    if extra_images:
        principal = pd.read_csv(ROOT / "labels_principal.csv")
        principal = principal[principal["label_principal"].isin(classes)]
        known = set(df["filename"])
        pool = principal[~principal["filename"].isin(known)].copy()
        run_id = pool["filename"].str.replace(r"_Cam_[TB]_\d+_\d+\.jpg$", "", regex=True)
        extra = pd.DataFrame({
            "chataigne_id": "extra_" + pool["filename"].str.replace(".jpg", "", regex=False),
            "label": pool["label_principal"].values,
            "label_idx": pool["label_principal"].map({c: i for i, c in enumerate(classes)}).values,
            "run_id": run_id.values, "year": pool["year"].values,
            "cam_num": pool["cam_num"].values, "filename": pool["filename"].values,
            "cam_position": pool["cam_position"].values, "extra": True,
        })
        for p in protocols:
            # Jamais en validation ni en test. Et jamais dans la campagne (A) ou le canal (C)
            # réservés au test : sans cette règle, des images non appariées de la campagne de test
            # entreraient dans l'entraînement et fausseraient le protocole inter-campagne.
            if p.startswith("A1"):
                extra[p] = np.where(extra["year"] == 2025, "train", "drop")
            elif p.startswith("A2"):
                extra[p] = np.where(extra["year"] == 2026, "train", "drop")
            elif p.startswith("C_"):
                held_out = int(p.rsplit("cam", 1)[1])
                extra[p] = np.where(extra["cam_num"] != held_out, "train", "drop")
            else:
                extra[p] = "train"
        df = pd.concat([df, extra[df.columns]], ignore_index=True)

    return df.reset_index(drop=True)


def build_transforms(image_size=224, train=True):
    norm = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(), norm,
        ])
    return transforms.Compose([
        transforms.Resize((image_size, image_size)), transforms.ToTensor(), norm,
    ])


class PairedChestnutDataset(Dataset):
    """Une châtaigne = deux images liées. Renvoie (views[2,C,H,W], mask[2], label)."""

    def __init__(self, df, source_dir, transform=None, roi_map=None, crop_roi=True,
                 view_dropout=0.0, seed=42):
        self.df = df.reset_index(drop=True)
        self.source_dir = Path(source_dir)
        self.transform = transform
        self.roi_map = roi_map
        self.crop_roi = crop_roi
        self.view_dropout = view_dropout
        self.seed = seed
        self._rng = None

    def __len__(self):
        return len(self.df)

    def _load(self, filename):
        path = self.source_dir / filename
        if self.crop_roi and self.source_dir == IMAGES_DIR:
            im = crop_roi_image(path, self.roi_map[filename])
        else:
            im = Image.open(path).convert("RGB")
        return self.transform(im)

    def __getitem__(self, idx):
        if self._rng is None:                      # une graine par worker
            self._rng = np.random.default_rng(self.seed + os.getpid())
        row = self.df.iloc[idx]
        views = torch.stack([self._load(row["filename_top"]), self._load(row["filename_bottom"])])
        mask = torch.ones(2)
        if self.view_dropout > 0 and self._rng.random() < self.view_dropout:
            drop = int(self._rng.integers(0, 2))
            views[drop].zero_()
            mask[drop] = 0.0
        return views, mask, int(row["label_idx"])


def make_loaders(protocol, splits=None, image_size=224, batch_size=32, num_workers=6,
                 crop_roi=True, view_dropout=0.0, seed=42, subset=None,
                 splits_csv=None, classes=None):
    """DataLoaders train/val/test pour un protocole de `splits_paires.csv`.

    `crop_roi=True` lit le cache de vignettes (`images_roi/`) ; `crop_roi=False` lit les images
    brutes (ablation du recadrage).
    """
    splits = load_splits(splits_csv, classes) if splits is None else splits
    if crop_roi:
        files = pd.concat([splits.filename_top, splits.filename_bottom]).tolist()
        ensure_roi_cache(files)
        roi_map = load_roi_map()
        build_crop_cache(files, roi_map)
    else:
        roi_map = None
    if crop_roi:
        source = CROPS_DIR
    else:
        source = IMAGES_DIR

    loaders = {}
    for name in ["train", "val", "test"]:
        sub = splits[splits[protocol] == name]
        if subset:
            sub = pd.concat([g.sample(min(len(g), subset), random_state=seed)
                             for _, g in sub.groupby("label")])
        ds = PairedChestnutDataset(
            sub, source, transform=build_transforms(image_size, train=(name == "train")),
            roi_map=roi_map, crop_roi=crop_roi,
            view_dropout=view_dropout if name == "train" else 0.0, seed=seed)
        loaders[name] = DataLoader(
            ds, batch_size=batch_size, shuffle=(name == "train"), num_workers=num_workers,
            persistent_workers=num_workers > 0, pin_memory=False,
            drop_last=(name == "train" and len(ds) > batch_size))
    return loaders
