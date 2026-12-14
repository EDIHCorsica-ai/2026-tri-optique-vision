"""Construit le jeu de données à l'échelle du fruit (3 classes) et ses découpages figés.

Entrée : `chataignes_matching.csv` (une ligne par image non vide, produite par
`labeling_tool/matching_app.py` ou `chataigne_matching.align_and_save_all`), où les deux vues
d'un même fruit partagent un `chataigne_id`.

Sorties :
    training/chataignes_paires.csv   une ligne par fruit vu des deux côtés
    training/splits_paires.csv       la même table, avec une colonne par protocole

Protocoles (une colonne chacun, valeurs train / val / test) :
    B_random      70/15/15, stratifié par classe, groupé par fruit. Il partage les sessions
                  d'acquisition entre entraînement et test : c'est une borne optimiste.
    A1_test2026   test = toute la campagne 2026, entraînement/validation (85/15) sur 2025.
                  Mesure la généralisation à une récolte jamais vue.

Les découpages sont figés et exportés avant tout entraînement, jamais recalculés dans une boucle
d'expérience. Trois vérifications anti-fuite sont rejouées à chaque construction.

Usage : python training/build_pairs.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MATCHING_CSV = ROOT / "chataignes_matching.csv"
PAIRS_CSV = ROOT / "training" / "chataignes_paires.csv"
SPLITS_CSV = ROOT / "training" / "splits_paires.csv"

CLASSES = ["Conforme", "NON Conforme", "PIETRA"]
SEED = 42
TEST_YEAR = 2026
PROTOCOLS = ["A1_test2026", "B_random"]

EXPORT_COLS = ["chataigne_id", "label", "label_idx", "run_id", "year", "cam_num",
               "filename_top", "filename_bottom", "sample_num_top", "sample_num_bottom",
               "area_top", "area_bottom", "area_mean", "area_absdiff",
               "chunk_top", "chunk_bottom", "multiple_top", "multiple_bottom",
               "confidence", "size_delta", "low_confidence", "secondary_mismatch"]
SPLIT_COLS = ["chataigne_id", "label", "run_id", "year", "cam_num",
              "filename_top", "filename_bottom"]


def build_pairs_table(matching: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par châtaigne : les deux vues côte à côte.

    Vérifie deux invariants plutôt que de les supposer : un `chataigne_id` porte au plus une
    image par position caméra, et les deux vues d'un fruit portent le même label. Les fruits sans
    contrepartie (`missing_pair`) sont gardés avec `n_views == 1`.
    """
    m = matching.copy()

    per_id = m.groupby("chataigne_id")["cam_position"].agg(list)
    bad = per_id[per_id.apply(lambda v: sorted(v) not in (["B", "T"], ["B"], ["T"]))]
    assert bad.empty, f"chataigne_id avec une composition de vues inattendue : {bad.head()}"
    assert not m["label_mismatch"].astype(bool).any(), "labels divergents entre les deux vues d'un fruit"

    top = m[m.cam_position == "T"]
    bot = m[m.cam_position == "B"]
    keys = ["chataigne_id", "run_id", "year", "cam_num", "label", "missing_pair",
            "confidence", "size_delta", "low_confidence", "secondary_mismatch"]
    per_view = ["filename", "sample_num", "area", "chunk", "multiple"]

    def view(df, suffix):
        return df[["chataigne_id", *per_view]].rename(columns={c: f"{c}_{suffix}" for c in per_view})

    base = pd.concat([top[keys], bot[keys]]).drop_duplicates("chataigne_id")
    pairs = (base
             .merge(view(top, "top"), on="chataigne_id", how="left")
             .merge(view(bot, "bottom"), on="chataigne_id", how="left"))

    pairs["n_views"] = pairs[["filename_top", "filename_bottom"]].notna().sum(axis=1)
    pairs["paired"] = pairs["n_views"] == 2
    pairs["area_mean"] = pairs[["area_top", "area_bottom"]].mean(axis=1)
    pairs["area_absdiff"] = (pairs["area_top"] - pairs["area_bottom"]).abs()

    assert pairs["n_views"].sum() == len(m)
    assert pairs.loc[~pairs.paired, "missing_pair"].astype(bool).all()
    return pairs.sort_values("chataigne_id").reset_index(drop=True)


def stratified_group_split(df, group_col="chataigne_id", label_col="label", fracs=(0.70, 0.15),
                           names=("train", "val", "test"), seed=SEED):
    """Découpe par groupe (un fruit), en stratifiant sur le label du groupe.

    `fracs` donne les parts des deux premiers sous-ensembles, le reste va au troisième
    (`names[2]`) : names=("train", "val", "train") fait un simple découpage train/val.
    """
    rng = np.random.default_rng(seed)
    assignment = {}
    groups = df[[group_col, label_col]].drop_duplicates(group_col)
    for _, sub in groups.groupby(label_col):
        gids = sub[group_col].to_numpy()
        rng.shuffle(gids)
        n_tr, n_va = int(round(len(gids) * fracs[0])), int(round(len(gids) * fracs[1]))
        for gid in gids[:n_tr]:
            assignment[gid] = names[0]
        for gid in gids[n_tr:n_tr + n_va]:
            assignment[gid] = names[1]
        for gid in gids[n_tr + n_va:]:
            assignment[gid] = names[2]
    return df[group_col].map(assignment)


def holdout_split(df, test_mask, seed=SEED):
    """Test = les unités sélectionnées par `test_mask` ; le reste en train/val 85/15, groupé par
    fruit et stratifié par classe."""
    out = pd.Series(index=df.index, dtype=object)
    out[test_mask] = "test"
    inner = df[~test_mask]
    out[~test_mask] = stratified_group_split(inner, fracs=(0.85, 0.15),
                                             names=("train", "val", "train"), seed=seed)
    assert out.notna().all()
    return out


def add_protocols(df, seed=SEED):
    """Ajoute une colonne par protocole de `PROTOCOLS`."""
    df = df.copy()
    df["A1_test2026"] = holdout_split(df, df["year"] == TEST_YEAR, seed).values
    df["B_random"] = stratified_group_split(df, fracs=(0.70, 0.15), seed=seed).values
    return df


def check_no_leak(df, protocol):
    """Aucun fruit ni aucune image dans deux sous-ensembles ; pour A1, aucun run commun entre
    entraînement/validation et test."""
    s = df[protocol]
    assert s.notna().all(), f"{protocol}: assignation manquante"
    per_id = df.assign(_split=s.values).groupby("chataigne_id")["_split"].nunique()
    assert (per_id == 1).all(), f"{protocol}: un fruit dans plusieurs sous-ensembles"

    seen = {}
    for split_name in ["train", "val", "test"]:
        sub = df[s == split_name]
        for f in pd.concat([sub.filename_top, sub.filename_bottom]).dropna():
            assert seen.setdefault(f, split_name) == split_name, f"{protocol}: image {f} dans deux sous-ensembles"

    if protocol.startswith("A"):
        runs_tr = set(df.loc[s != "test", "run_id"])
        runs_te = set(df.loc[s == "test", "run_id"])
        assert not (runs_tr & runs_te), f"{protocol}: runs partagés {runs_tr & runs_te}"


def build(matching: pd.DataFrame):
    """Retourne (table des fruits appariés, table des découpages)."""
    pairs = build_pairs_table(matching)
    work = pairs[pairs.paired].copy()
    work["label_idx"] = work["label"].map({c: i for i, c in enumerate(CLASSES)})
    assert work["label_idx"].notna().all(), f"label hors de {CLASSES}"
    work["label_idx"] = work["label_idx"].astype(int)
    work = add_protocols(work.reset_index(drop=True))
    for p in PROTOCOLS:
        check_no_leak(work, p)
    return work[EXPORT_COLS].copy(), work[SPLIT_COLS + PROTOCOLS].copy()


def main():
    matching = pd.read_csv(MATCHING_CSV)
    pairs, splits = build(matching)
    pairs.to_csv(PAIRS_CSV, index=False)
    splits.to_csv(SPLITS_CSV, index=False)
    print(f"écrit {PAIRS_CSV.relative_to(ROOT)} et {SPLITS_CSV.relative_to(ROOT)} — {len(pairs)} fruits appariés")
    for p in PROTOCOLS:
        print(f"\n--- {p} ---")
        print(pd.crosstab(splits[p], splits["label"]).reindex(index=["train", "val", "test"],
                                                              columns=CLASSES, fill_value=0))


if __name__ == "__main__":
    main()
