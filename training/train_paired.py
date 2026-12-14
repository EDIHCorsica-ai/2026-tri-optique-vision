"""Entraînement d'un classifieur à deux vues (Haut/Bas) à l'échelle du fruit.

Objectif de sélection : la **précision sur la classe Conforme** sous contrainte, pilotée par un
seuil de décision choisi sur la validation (voir `paired_metrics.select_threshold`). Le meilleur
checkpoint est celui qui maximise le **rappel Conforme atteignable à précision >= cible**, ce qui
est exactement la quantité utile en production (combien de bonnes châtaignes on récupère, une fois
garanti que le lot conforme est pur à 95 %).

Usage :
    python training/train_paired.py --name c4_B_concat --protocol B_random --splits-csv splits_paires4.csv \
        --n-classes 4 --fusion concat --epochs 10 --image-size 176 --batch-size 64
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from paired_data import CLASSES, CLASSES4, ROOT, make_loaders
from paired_metrics import (balanced_accuracy, per_class_report, precision_recall_at,
                            select_threshold, wilson_ci)
from paired_model import TwoViewNet, n_params

RUNS_DIR = ROOT / "training" / "runs" / "paired"
CONFORME = 0


@dataclass
class Config:
    name: str = "run"
    protocol: str = "A1_test2026"
    splits_csv: str = "splits_paires.csv"   # "splits_paires4.csv" pour les 4 classes (avec Vide)
    n_classes: int = 3                      # 3 (fruits) ou 4 (fruits + opercule vide)
    arch: str = "mobilenet_v3_small"
    fusion: str = "concat"
    shared: bool = True
    pretrained: bool = True
    crop_roi: bool = True
    image_size: int = 224
    view_dropout: float = 0.0
    dropout: float = 0.2
    batch_size: int = 32
    epochs: int = 15
    lr: float = 3e-4
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    label_smoothing: float = 0.0
    binary: bool = False                   # True : Conforme vs tout le reste (2 classes)
    class_weighting: str = "balanced"      # "balanced" | "none"
    conforme_weight_scale: float = 1.0     # < 1 : décourage les prédictions Conforme (gagne en précision)
    target_precision: float = 0.95
    num_workers: int = 6
    seed: int = 42
    device: str = "auto"


def get_device(cfg_device):
    if cfg_device != "auto":
        return torch.device(cfg_device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def to_binary(y):
    """Conforme (0) vs tout le reste (1)."""
    return (np.asarray(y) != CONFORME).astype(np.int64)


@torch.no_grad()
def infer(net, loader, device, tta=False):
    """Renvoie (probs [N,3], y_true [N]). `tta` moyenne les 4 symétries du carré (flips)."""
    net.eval()
    all_p, all_y = [], []
    for views, mask, y in loader:
        views, mask = views.to(device), mask.to(device)
        logits = net(views, mask).softmax(1)
        if tta:
            for dims in ([-1], [-2], [-1, -2]):
                logits = logits + net(torch.flip(views, dims=dims), mask).softmax(1)
            logits = logits / 4
        all_p.append(logits.cpu())
        all_y.append(y)
    return torch.cat(all_p).numpy(), torch.cat(all_y).numpy()


def objective(probs, y_true, target_precision):
    """Rappel Conforme atteignable à précision >= cible (0 si la cible est hors de portée)."""
    sel = select_threshold(probs, y_true, CONFORME, target_precision, conservative=True)
    if sel is None:
        sel_loose = select_threshold(probs, y_true, CONFORME, target_precision, conservative=False)
        if sel_loose is None:
            # cible inatteignable : on se rabat sur la meilleure précision obtenue
            best = max((precision_recall_at(probs, y_true, CONFORME, t)
                        for t in np.linspace(0, 1, 201)),
                       key=lambda m: (m["precision"] if m["n_pred"] >= 50 else -1))
            return 0.0, best
        return 0.0, sel_loose
    return sel["recall"], sel


def run(cfg: Config, verbose=True):
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.multiprocessing.set_sharing_strategy("file_system")

    out_dir = RUNS_DIR / cfg.name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))

    device = get_device(cfg.device)
    base_classes = CLASSES4 if cfg.n_classes == 4 else CLASSES
    loaders = make_loaders(cfg.protocol, image_size=cfg.image_size, batch_size=cfg.batch_size,
                           num_workers=cfg.num_workers, crop_roi=cfg.crop_roi,
                           view_dropout=cfg.view_dropout, seed=cfg.seed,
                           splits_csv=cfg.splits_csv, classes=base_classes)
    sizes = {k: len(v.dataset) for k, v in loaders.items()}

    classes = ["Conforme", "Non conforme (tout)"] if cfg.binary else base_classes
    net = TwoViewNet(cfg.arch, len(classes), cfg.fusion, cfg.shared,
                     cfg.pretrained, cfg.dropout).to(device)

    counts = (loaders["train"].dataset.df["label"].value_counts()
              .reindex(base_classes, fill_value=0).to_numpy())
    if cfg.binary:
        counts = np.array([counts[CONFORME], counts.sum() - counts[CONFORME]])
    if cfg.class_weighting == "balanced":
        w = counts.sum() / (len(classes) * np.maximum(counts, 1))
    else:
        w = np.ones(len(classes))
    w[CONFORME] *= cfg.conforme_weight_scale
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float, device=device),
                                    label_smoothing=cfg.label_smoothing)
    optimizer = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    if verbose:
        print(f"[{cfg.name}] {sizes} fruits | {n_params(net)/1e6:.2f} M params | device={device}",
              flush=True)

    history, best = [], {"objective": -1.0}
    for epoch in range(cfg.epochs):
        net.train()
        t0, running = time.time(), 0.0
        for views, mask, y in loaders["train"]:
            if cfg.binary:
                y = torch.as_tensor(to_binary(y.numpy()))
            views, mask, y = views.to(device), mask.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(net(views, mask), y)
            loss.backward()
            if cfg.grad_clip:
                nn.utils.clip_grad_norm_(net.parameters(), cfg.grad_clip)
            optimizer.step()
            running += loss.item() * y.size(0)
        scheduler.step()

        probs, y_true = infer(net, loaders["val"], device)
        if cfg.binary:
            y_true = to_binary(y_true)
        recall_at_p, sel = objective(probs, y_true, cfg.target_precision)
        argmax_pred = probs.argmax(1)
        rep = per_class_report(y_true, argmax_pred, classes)
        row = {
            "epoch": epoch + 1,
            "train_loss": running / max(len(loaders["train"].dataset), 1),
            "val_bal_acc": balanced_accuracy(y_true, argmax_pred, len(classes)),
            "val_conforme_recall_argmax": rep.loc["Conforme", "rappel"],
            "val_conforme_precision_argmax": rep.loc["Conforme", "précision"],
            "val_recall_at_target_precision": recall_at_p,
            "val_tau": sel["tau"] if sel else np.nan,
            "val_precision_at_tau": sel["precision"] if sel else np.nan,
            "secs": time.time() - t0,
        }
        history.append(row)
        if verbose:
            print(f"  ep{epoch+1:02d} loss={row['train_loss']:.3f} "
                  f"bal_acc={row['val_bal_acc']:.3f} "
                  f"P(Conf)={row['val_conforme_precision_argmax']:.3f} "
                  f"R@P{cfg.target_precision:.2f}={recall_at_p:.3f} "
                  f"({row['secs']:.0f}s)", flush=True)

        if recall_at_p > best["objective"]:
            best = {"objective": recall_at_p, "epoch": epoch + 1, "tau": row["val_tau"]}
            torch.save(net.state_dict(), out_dir / "best_model.pt")
        pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)

    # ---- évaluation finale : seuil choisi sur la validation, appliqué au test -----------
    net.load_state_dict(torch.load(out_dir / "best_model.pt", map_location=device))
    val_probs, val_y = infer(net, loaders["val"], device, tta=True)
    test_probs, test_y = infer(net, loaders["test"], device, tta=True)
    if cfg.binary:
        val_y, test_y = to_binary(val_y), to_binary(test_y)
    np.savez_compressed(out_dir / "probs.npz", val_probs=val_probs, val_y=val_y,
                        test_probs=test_probs, test_y=test_y)
    # Même chose sans moyenne des symétries : c'est ce que l'application embarquée exécute.
    val_p0, _ = infer(net, loaders["val"], device, tta=False)
    test_p0, _ = infer(net, loaders["test"], device, tta=False)
    np.savez_compressed(out_dir / "probs_notta.npz", val_probs=val_p0, val_y=val_y,
                        test_probs=test_p0, test_y=test_y)
    sel0 = select_threshold(val_p0, val_y, CONFORME, cfg.target_precision, conservative=True)
    tau0 = sel0["tau"] if sel0 else 1.0
    m0 = precision_recall_at(test_p0, test_y, CONFORME, tau0)
    lo0, hi0 = wilson_ci(m0["tp"], m0["n_pred"])

    sel = select_threshold(val_probs, val_y, CONFORME, cfg.target_precision, conservative=True)
    tau = sel["tau"] if sel else 1.0
    test_at_tau = precision_recall_at(test_probs, test_y, CONFORME, tau)
    lo, hi = wilson_ci(test_at_tau["tp"], test_at_tau["n_pred"])
    test_argmax = per_class_report(test_y, test_probs.argmax(1), classes)

    result = {
        **asdict(cfg),
        "n_train": sizes["train"], "n_val": sizes["val"], "n_test": sizes["test"],
        "params_M": round(n_params(net) / 1e6, 3),
        "best_epoch": best["epoch"],
        "val_recall_at_target": best["objective"],
        "tau": tau,
        "test_precision_at_tau": test_at_tau["precision"],
        "test_precision_ci_low": lo, "test_precision_ci_high": hi,
        "test_recall_at_tau": test_at_tau["recall"],
        "test_n_pred_conforme": test_at_tau["n_pred"],
        "target_reached": bool(test_at_tau["precision"] is not np.nan
                               and test_at_tau["precision"] >= cfg.target_precision),
        "test_bal_acc_argmax": balanced_accuracy(test_y, test_probs.argmax(1), len(classes)),
        "test_conforme_precision_argmax": test_argmax.loc["Conforme", "précision"],
        "test_conforme_recall_argmax": test_argmax.loc["Conforme", "rappel"],
        "notta_tau": tau0, "notta_test_precision": m0["precision"],
        "notta_test_precision_ci_low": lo0, "notta_test_precision_ci_high": hi0,
        "notta_test_recall": m0["recall"], "notta_test_n_pred": m0["n_pred"],
    }
    (out_dir / "result.json").write_text(json.dumps(result, indent=2, default=float))
    if verbose:
        print(f"[{cfg.name}] tau={tau:.3f} -> test P(Conforme)={test_at_tau['precision']:.3f} "
              f"[{lo:.3f}, {hi:.3f}] R={test_at_tau['recall']:.3f} "
              f"sur {test_at_tau['n_pred']} prédictions Conforme", flush=True)
    return result


def main():
    ap = argparse.ArgumentParser()
    for f, t in [("name", str), ("protocol", str), ("arch", str), ("fusion", str)]:
        ap.add_argument(f"--{f}", type=t, default=getattr(Config(), f))
    ap.add_argument("--epochs", type=int, default=Config().epochs)
    ap.add_argument("--lr", type=float, default=Config().lr)
    ap.add_argument("--batch-size", type=int, default=Config().batch_size)
    ap.add_argument("--image-size", type=int, default=Config().image_size)
    ap.add_argument("--no-shared", action="store_true")
    ap.add_argument("--no-roi", action="store_true")
    ap.add_argument("--view-dropout", type=float, default=0.0)
    ap.add_argument("--conforme-weight-scale", type=float, default=1.0)
    ap.add_argument("--target-precision", type=float, default=0.95)
    ap.add_argument("--num-workers", type=int, default=Config().num_workers)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--splits-csv", default=Config().splits_csv,
                    help="splits_paires.csv (3 classes) ou splits_paires4.csv (4 classes, avec Vide)")
    ap.add_argument("--n-classes", type=int, choices=(3, 4), default=Config().n_classes)
    a = ap.parse_args()
    cfg = Config(name=a.name, protocol=a.protocol, splits_csv=a.splits_csv, n_classes=a.n_classes,
                 arch=a.arch, fusion=a.fusion,
                 shared=not a.no_shared, crop_roi=not a.no_roi, epochs=a.epochs, lr=a.lr,
                 batch_size=a.batch_size, image_size=a.image_size, view_dropout=a.view_dropout,
                 conforme_weight_scale=a.conforme_weight_scale,
                 target_precision=a.target_precision, num_workers=a.num_workers, seed=a.seed)
    run(cfg)


if __name__ == "__main__":
    main()
