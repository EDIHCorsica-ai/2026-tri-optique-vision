"""Recalcule, pour une exécution à deux vues déjà entraînée, les probabilités **sans** moyenne des
symétries sur validation ET test, et le point de fonctionnement dont le seuil est choisi sur la
validation.

Pourquoi : l'application embarquée n'applique pas la moyenne des quatre symétries (elle coûterait
quatre fois le calcul). Le seuil τ = 0,831 déployé pour `c4_B_concat` avait été lu sur la courbe de
test ; ce script donne le seuil et la performance honnêtes (validation -> test) pour la chaîne
réellement embarquée.

Usage :
    python training/reeval_notta.py c4_B_concat
"""

from __future__ import annotations

import json
import sys
from dataclasses import fields

import numpy as np
import torch

import train_paired as tp
from paired_data import CLASSES, CLASSES4, make_loaders
from paired_metrics import precision_recall_at, select_threshold, wilson_ci
from paired_model import TwoViewNet


def main(name):
    out = tp.RUNS_DIR / name
    raw = json.loads((out / "config.json").read_text())
    cfg = tp.Config(**{f.name: raw[f.name] for f in fields(tp.Config) if f.name in raw})
    cfg.num_workers = 2
    device = tp.get_device(cfg.device)
    classes = CLASSES4 if cfg.n_classes == 4 else CLASSES
    loaders = make_loaders(cfg.protocol, image_size=cfg.image_size, batch_size=cfg.batch_size,
                           num_workers=cfg.num_workers, crop_roi=cfg.crop_roi, seed=cfg.seed,
                           splits_csv=cfg.splits_csv, classes=classes)
    net = TwoViewNet(cfg.arch, len(classes), cfg.fusion, cfg.shared, cfg.pretrained,
                     cfg.dropout).to(device)
    net.load_state_dict(torch.load(out / "best_model.pt", map_location=device))
    vp, vy = tp.infer(net, loaders["val"], device, tta=False)
    tpb, ty = tp.infer(net, loaders["test"], device, tta=False)
    np.savez_compressed(out / "probs_notta.npz", val_probs=vp, val_y=vy, test_probs=tpb, test_y=ty)

    sel = select_threshold(vp, vy, tp.CONFORME, cfg.target_precision, conservative=True)
    tau = sel["tau"] if sel else 1.0
    m = precision_recall_at(tpb, ty, tp.CONFORME, tau)
    lo, hi = wilson_ci(m["tp"], m["n_pred"])
    res_path = out / "result.json"
    res = json.loads(res_path.read_text())
    res.update({"notta_tau": tau, "notta_test_precision": m["precision"],
                "notta_test_precision_ci_low": lo, "notta_test_precision_ci_high": hi,
                "notta_test_recall": m["recall"], "notta_test_n_pred": m["n_pred"]})
    res_path.write_text(json.dumps(res, indent=2, default=float))
    print(f"{name}: tau(val)={tau:.3f} -> test P={m['precision']:.3f} [{lo:.3f}, {hi:.3f}] "
          f"R={m['recall']:.3f} ({m['n_pred']} acceptés)")


if __name__ == "__main__":
    main(sys.argv[1])
