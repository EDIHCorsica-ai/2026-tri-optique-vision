"""Étend le jeu de données à l'échelle du fruit aux **4 classes** de production.

`build_pairs.py` travaille sur 3 classes parce que `chataignes_matching.csv` ne contient que les
images non vides : `build_channel_rows()` écarte explicitement les paires dont les deux côtés
sont `Vide`, puisqu'elles « ne correspondent à aucune châtaigne ».

Or, du point de vue de la machine, l'unité traitée n'est pas la châtaigne mais **le couple de
frames synchronisées (T, B)** : à chaque instant, l'opercule porte un fruit ou il est vide, et le
tri doit trancher les deux cas. Ce script rejoue donc le même alignement Needleman-Wunsch et
récupère les paires Vide/Vide écartées à l'export, pour produire une table à 4 classes :
Conforme / NON Conforme / PIETRA / Vide.

Sorties :
    training/chataignes_paires4.csv   une ligne par unité (fruit ou opercule vide)
    training/splits_paires4.csv       les mêmes protocoles que `build_pairs.py`

Usage : python training/build_pairs.py && python training/build_pairs4.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "labeling_tool"))
import chataigne_matching as cm  # noqa: E402
from build_pairs import PROTOCOLS, add_protocols, check_no_leak  # noqa: E402

CLASSES4 = ["Conforme", "NON Conforme", "PIETRA", "Vide"]
OUT_PAIRS = ROOT / "training" / "chataignes_paires4.csv"
OUT_SPLITS = ROOT / "training" / "splits_paires4.csv"
SEED = 42


def collect_vide_pairs():
    """Paires (T, B) présentes des deux côtés et Vide des deux côtés."""
    samples = cm.load_samples_index()
    areas = cm.load_area_lookup()
    use_area = bool(areas)
    rows = []
    for run_id in sorted(samples["run_id"].unique()):
        year = int(samples[samples["run_id"] == run_id]["year"].iloc[0])
        for cam_num in cm.available_channels(samples, run_id):
            top_seq = cm.channel_sequence(samples, run_id, "T", cam_num, areas)
            bot_seq = cm.channel_sequence(samples, run_id, "B", cam_num, areas)
            pairs = cm.align_channel(top_seq, bot_seq, use_area=use_area)
            idx = 0
            for p in pairs:
                t, b = p["top"], p["bottom"]
                if t is None or b is None:
                    continue
                if t["label"] != "Vide" or b["label"] != "Vide":
                    continue
                idx += 1
                rows.append({
                    "chataigne_id": f"{run_id}_cam{cam_num}_vide{idx:04d}",
                    "label": "Vide", "run_id": run_id, "year": year, "cam_num": cam_num,
                    "filename_top": t["filename"], "filename_bottom": b["filename"],
                    "area_top": t["area"], "area_bottom": b["area"],
                })
            print(f"  {run_id} cam{cam_num}: {idx} paires Vide/Vide", flush=True)
    return pd.DataFrame(rows)


def main():
    print("Alignement des canaux pour récupérer les paires Vide/Vide...", flush=True)
    vide = collect_vide_pairs()
    print(f"\n{len(vide)} unités Vide récupérées")

    pairs3 = pd.read_csv(ROOT / "training" / "chataignes_paires.csv")
    keep = ["chataigne_id", "label", "run_id", "year", "cam_num",
            "filename_top", "filename_bottom", "area_top", "area_bottom"]
    df = pd.concat([pairs3[keep], vide[keep]], ignore_index=True)
    df["label_idx"] = df["label"].map({c: i for i, c in enumerate(CLASSES4)})
    assert df["label_idx"].notna().all()
    df = df.sort_values(["run_id", "cam_num", "chataigne_id"]).reset_index(drop=True)

    df = add_protocols(df, SEED)
    for proto in PROTOCOLS:
        check_no_leak(df, proto)

    df.to_csv(OUT_PAIRS, index=False)
    df.to_csv(OUT_SPLITS, index=False)
    print(f"\nécrit {OUT_PAIRS.name} et {OUT_SPLITS.name} — {len(df)} unités")
    print(df["label"].value_counts().reindex(CLASSES4).to_frame("unités"))
    print("\nunités par classe et canal :")
    print(pd.crosstab(df["cam_num"], df["label"]).reindex(columns=CLASSES4, fill_value=0))
    for proto in PROTOCOLS:
        print(f"\n--- {proto} ---")
        print(pd.crosstab(df[proto], df["label"]).reindex(index=["train", "val", "test"],
                                                          columns=CLASSES4, fill_value=0))


if __name__ == "__main__":
    main()
