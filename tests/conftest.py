"""Générateurs de données synthétiques partagés par les tests.

Aucune image ni annotation réelle : les séquences de caméra, les tables d'appariement et les images
sont fabriquées ici, de façon déterministe.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import chataigne_matching as cm

CLASSES = ["Conforme", "NON Conforme", "PIETRA"]


def make_channel(rng, n_fruits, label, vide_rate=0.3):
    """Vérité terrain d'un canal : une suite d'opercules, vides ou portant un fruit d'une taille
    donnée (z-score). Renvoie une liste de dicts {truth, label, z}."""
    seq = []
    for k in range(n_fruits):
        if rng.random() < vide_rate:
            seq.append({"truth": k, "label": "Vide", "z": 0.0})
        else:
            seq.append({"truth": k, "label": label, "z": float(rng.normal())})
    return seq


def observe(seq, prefix, drop=(), noise=0.0, rng=None):
    """Vue d'une caméra sur la vérité terrain : certains opercules ne sont pas extraits (`drop`),
    la numérotation reste dense (le saut est invisible dans sample_num), la taille est bruitée."""
    out = []
    for item in seq:
        if item["truth"] in drop:
            continue
        z = item["z"] + (rng.normal(0, noise) if noise and item["label"] != "Vide" else 0.0)
        out.append({
            "filename": f"{prefix}_{len(out)}.jpg",
            "sample_num": len(out),
            "label": item["label"],
            "area": z,
            "z": z,
            "truth": item["truth"],
        })
    return out


def synthetic_matching(seed=0, years=(2025, 2026), n_per_channel=40, cams=(1, 2, 3)):
    """Table `chataignes_matching.csv` synthétique : pour chaque (année, classe, canal), un run
    à une seule classe (comme les vraies sessions d'acquisition), aligné par Needleman-Wunsch."""
    rng = np.random.default_rng(seed)
    rows = []
    for year in years:
        for label in CLASSES:
            run_id = f"{year}_{label.replace(' ', '_')}"
            for cam in cams:
                truth = make_channel(rng, n_per_channel, label)
                drop_t = {int(rng.integers(5, n_per_channel - 5))}
                drop_b = {int(rng.integers(5, n_per_channel - 5))}
                top = observe(truth, f"{run_id}_Cam_T_{cam}", drop_t, 0.1, rng)
                bot = observe(truth, f"{run_id}_Cam_B_{cam}", drop_b, 0.1, rng)
                pairs = cm.align_channel(top, bot)
                rows += cm.build_channel_rows(run_id, year, cam, pairs, tags_lookup={})
    return pd.DataFrame(rows)


@pytest.fixture(scope="session")
def matching_df():
    return synthetic_matching()
