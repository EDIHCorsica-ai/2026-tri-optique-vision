"""Classifieur **mono-vue** : une image, une prédiction, aucun appariement Haut/Bas requis.

C'est l'alternative au modèle à deux vues quand l'application ne peut pas (ou ne veut pas)
garantir que les frames T et B livrées au modèle sont le même instant réel. Un seul réseau est
appliqué indépendamment à chacun des 12 flux caméra.

Le découpage train/val/test est celui de la table appariée, éclaté en images : les deux vues d'un
fruit restent du même côté, donc les jeux de test sont **exactement** ceux du modèle à deux vues
et la comparaison est directe. `--extra-images` ajoute à l'entraînement seulement toutes les
images qu'aucun fruit apparié ne couvrait — c'est le bénéfice propre de l'abandon de
l'appariement, et il ne touche ni la validation ni le test.

Deux lectures des résultats sont rapportées :
  - **par image** : ce que fait l'application si elle décide flux par flux ;
  - **par fruit** : moyenne des probabilités des deux vues, si elle sait encore les regrouper au
    moment de la décision (regroupement a posteriori, sans contrainte sur le modèle).

Usage :
    python training/train_single.py --name sv_B_extra --protocol B_random --extra-images
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from model import build_model
from paired_data import (CLASSES4, CROPS_DIR, ROOT, build_crop_cache,
                         build_image_splits, build_transforms, ensure_roi_cache, load_roi_map)
from paired_metrics import (balanced_accuracy, per_class_report, precision_recall_at,
                            select_threshold, wilson_ci)

RUNS_DIR = ROOT / "training" / "runs" / "single"
CONFORME = 0


@dataclass
class Config:
    name: str = "sv_B"
    protocol: str = "B_random"
    splits_csv: str = "splits_paires4.csv"
    n_classes: int = 4
    extra_images: bool = True
    arch: str = "mobilenet_v3_small"
    pretrained: bool = True
    image_size: int = 176
    batch_size: int = 64
    epochs: int = 10
    lr: float = 3e-4
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    target_precision: float = 0.95
    num_workers: int = 4
    seed: int = 42


class SingleViewDataset(Dataset):
    def __init__(self, df, source_dir, transform):
        self.df = df.reset_index(drop=True)
        self.source_dir = Path(source_dir)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        im = Image.open(self.source_dir / row["filename"]).convert("RGB")
        return self.transform(im), int(row["label_idx"])


def make_loaders(cfg):
    classes = CLASSES4 if cfg.n_classes == 4 else None
    df = build_image_splits(cfg.splits_csv, classes, extra_images=cfg.extra_images)
    ensure_roi_cache(df["filename"].tolist())
    build_crop_cache(df["filename"].tolist(), load_roi_map())
    loaders, frames = {}, {}
    for name in ["train", "val", "test"]:
        sub = df[df[cfg.protocol] == name].reset_index(drop=True)
        ds = SingleViewDataset(sub, CROPS_DIR, build_transforms(cfg.image_size, train=(name == "train")))
        loaders[name] = DataLoader(ds, batch_size=cfg.batch_size, shuffle=(name == "train"),
                                   num_workers=cfg.num_workers,
                                   persistent_workers=cfg.num_workers > 0,
                                   drop_last=(name == "train"))
        frames[name] = sub
    return loaders, frames


@torch.no_grad()
def infer(net, loader, device):
    net.eval()
    ps, ys = [], []
    for x, y in loader:
        ps.append(net(x.to(device)).softmax(1).cpu())
        ys.append(y)
    return torch.cat(ps).numpy(), torch.cat(ys).numpy()


def aggregate_to_fruit(probs, y, frame):
    """Moyenne des probabilités des deux vues d'un même fruit (les images `extra` sont ignorées)."""
    df = frame.copy()
    df["_i"] = np.arange(len(df))
    df = df[~df["extra"]]
    g = df.groupby("chataigne_id")
    ids = [k for k, v in g.groups.items() if len(v) == 2]
    sub = df[df["chataigne_id"].isin(ids)]
    order = sub.groupby("chataigne_id")["_i"].apply(list)
    idx = np.array(order.tolist())
    fruit_probs = probs[idx].mean(axis=1)
    fruit_y = y[idx[:, 0]]
    assert (y[idx[:, 0]] == y[idx[:, 1]]).all(), "labels divergents entre vues d'un fruit"
    return fruit_probs, fruit_y, list(order.index)


def report(probs, y, tau, classes, titre):
    m = precision_recall_at(probs, y, CONFORME, tau)
    lo, hi = wilson_ci(m["tp"], m["n_pred"])
    print(f"\n--- {titre} (n={len(y)}, tau={tau:.3f}) ---")
    print(f"  exactitude argmax      : {float((probs.argmax(1) == y).mean()):.4f}")
    print(f"  exactitude équilibrée  : {balanced_accuracy(y, probs.argmax(1), len(classes)):.4f}")
    print(f"  Conforme @tau          : P={m['precision']:.4f} [{lo:.3f}, {hi:.3f}] "
          f"R={m['recall']:.4f} sur {m['n_pred']} prédictions")
    print(per_class_report(y, probs.argmax(1), classes).round(3).to_string())
    return {"n": len(y), "tau": tau, "accuracy": float((probs.argmax(1) == y).mean()),
            "precision": m["precision"], "ci_low": lo, "ci_high": hi,
            "recall": m["recall"], "n_pred": m["n_pred"]}


def run(cfg: Config):
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.multiprocessing.set_sharing_strategy("file_system")

    out_dir = RUNS_DIR / cfg.name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))

    device = torch.device("cuda" if torch.cuda.is_available()
                          else "mps" if torch.backends.mps.is_available() else "cpu")
    loaders, frames = make_loaders(cfg)
    classes = CLASSES4 if cfg.n_classes == 4 else None
    print(f"[{cfg.name}] images: " + str({k: len(v.dataset) for k, v in loaders.items()})
          + f" | extra={cfg.extra_images} | device={device}", flush=True)

    net = build_model(cfg.arch, len(classes), cfg.pretrained).to(device)
    counts = frames["train"]["label"].value_counts().reindex(classes, fill_value=0).to_numpy()
    w = counts.sum() / (len(classes) * np.maximum(counts, 1))
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float, device=device))
    optimizer = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    history, best = [], -1.0
    for epoch in range(cfg.epochs):
        net.train()
        t0, running = time.time(), 0.0
        for x, y in loaders["train"]:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(net(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), cfg.grad_clip)
            optimizer.step()
            running += loss.item() * y.size(0)
        scheduler.step()

        vp, vy = infer(net, loaders["val"], device)
        # sélection sur l'objectif de production : rappel Conforme à précision >= cible,
        # mesuré **par fruit** (c'est le fruit qu'on trie, pas l'image)
        fp, fy, _ = aggregate_to_fruit(vp, vy, frames["val"])
        sel = select_threshold(fp, fy, CONFORME, cfg.target_precision, conservative=True)
        obj = sel["recall"] if sel else 0.0
        row = {"epoch": epoch + 1, "train_loss": running / len(loaders["train"].dataset),
               "val_acc_image": float((vp.argmax(1) == vy).mean()),
               "val_acc_fruit": float((fp.argmax(1) == fy).mean()),
               "val_recall_at_target_fruit": obj,
               "val_tau": sel["tau"] if sel else np.nan, "secs": time.time() - t0}
        history.append(row)
        print(f"  ep{epoch+1:02d} loss={row['train_loss']:.3f} acc_img={row['val_acc_image']:.3f} "
              f"acc_fruit={row['val_acc_fruit']:.3f} R@P{cfg.target_precision:.2f}={obj:.3f} "
              f"({row['secs']:.0f}s)", flush=True)
        if obj > best:
            best = obj
            torch.save(net.state_dict(), out_dir / "best_model.pt")
        pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)

    net.load_state_dict(torch.load(out_dir / "best_model.pt", map_location=device))
    vp, vy = infer(net, loaders["val"], device)
    tp, ty = infer(net, loaders["test"], device)
    fvp, fvy, _ = aggregate_to_fruit(vp, vy, frames["val"])
    ftp, fty, fids = aggregate_to_fruit(tp, ty, frames["test"])

    tau_img = (select_threshold(vp, vy, CONFORME, cfg.target_precision, conservative=True) or {"tau": 1.0})["tau"]
    tau_fruit = (select_threshold(fvp, fvy, CONFORME, cfg.target_precision, conservative=True) or {"tau": 1.0})["tau"]

    r_img = report(tp, ty, tau_img, classes, "TEST — décision par image (sans appariement)")
    r_fruit = report(ftp, fty, tau_fruit, classes, "TEST — décision par fruit (moyenne des 2 vues)")

    np.savez_compressed(out_dir / "probs.npz", val_probs=vp, val_y=vy, test_probs=tp, test_y=ty,
                        fruit_test_probs=ftp, fruit_test_y=fty)
    frames["test"].to_csv(out_dir / "test_frame.csv", index=False)
    result = {**asdict(cfg), "image_level": r_img, "fruit_level": r_fruit,
              "tau_image": tau_img, "tau_fruit": tau_fruit,
              "n_train_images": len(loaders["train"].dataset)}
    (out_dir / "result.json").write_text(json.dumps(result, indent=2, default=float))
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="sv_B")
    ap.add_argument("--protocol", default="B_random")
    ap.add_argument("--arch", default="mobilenet_v3_small")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--image-size", type=int, default=176)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--extra-images", action="store_true")
    ap.add_argument("--num-workers", type=int, default=4)
    a = ap.parse_args()
    run(Config(name=a.name, protocol=a.protocol, arch=a.arch, epochs=a.epochs,
               image_size=a.image_size, batch_size=a.batch_size,
               extra_images=a.extra_images, num_workers=a.num_workers))


if __name__ == "__main__":
    main()
