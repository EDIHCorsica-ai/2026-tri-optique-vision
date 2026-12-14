"""Logique de correspondance Haut (Top) / Bas (Bottom) entre châtaignes.

Contexte physique : les châtaignes arrivent par une goulotte sur une
fourchette, sont récupérées par un tambour tournant, et passent sur
l'opercule transparente visible sur les images. Les caméras T et B voient
**au même instant réel** la même châtaigne. Les vidéos T et B ont été
lancées/arrêtées de façon asynchrone, puis des images en ont été extraites via
un indicateur visuel cyclique — un seuil parfois insuffisant a fait que
certaines châtaignes n'ont jamais été extraites, côté T comme côté B.

Point clé : **un saut d'extraction est invisible dans `sample_num`** (la
numérotation reste dense et se décale silencieusement). Aucune arithmétique de
décalage ne peut donc le rattraper — c'est un problème d'**alignement de
séquences** avec délétions indépendantes de chaque côté, résolu ici par
Needleman-Wunsch (alignement global à extrémités libres, pour absorber le
démarrage asynchrone des deux vidéos).

Signal utilisé pour aligner :
- le label principal, seulement en binaire **Vide / non-Vide** (chaque run ne
  contient qu'une seule classe non-Vide, il n'apporte rien de plus) ;
- la **surface de la châtaigne** (`chataignes_features.csv`, produit par
  `extract_features.py`) : une grosse châtaigne est grosse des deux côtés.
  Mesuré à +10 % au-dessus du hasard, contre +4 % pour le label seul.
- les tags `chunk`/`multiple` sont volontairement **exclus du score** : ils
  dépendent de l'angle de vue (+2,8 % au-dessus du hasard seulement) et
  servent donc de validation indépendante plutôt que de critère.

Le résultat (`chataignes_matching.csv`) contient une ligne par image, chacune
pointant vers son image liée sur l'autre caméra.

Aucune dépendance à Streamlit ici : ce module est testable en ligne de commande.
"""

import os
import re

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMAGES_DIR = os.path.join(ROOT, "images")
LABELS_PRINCIPAL_CSV = os.path.join(ROOT, "labels_principal.csv")
MATCHING_CSV = os.path.join(ROOT, "chataignes_matching.csv")
MATCH_CSV = os.path.join(ROOT, "match.csv")
FEATURES_CSV = os.path.join(ROOT, "chataignes_features.csv")

FILENAME_PATTERN = re.compile(
    r"^(?P<year>\d{4})_(?P<label>NON_Conforme|Conforme|PIETRA)"
    r"(?:_(?P<batch>\d+))?_Cam_(?P<pos>[TB])_(?P<cam>\d+)_(?P<sample>\d+)\.jpg$"
)

# --- Paramètres de l'alignement ---------------------------------------------
# Réglés pour privilégier la FIABILITÉ : une paire dont les tailles divergent
# nettement est marquée douteuse plutôt que présentée comme sûre.
SCORE_MATCH = 5.0          # deux non-Vide de taille identique
SCORE_SIZE_WEIGHT = 2.5    # pénalité par écart-type de différence de taille
SCORE_VIDE_MATCH = 1.0     # deux Vide (accord faible : Vide est très fréquent)
SCORE_VIDE_VS_REAL = -3.0  # un Vide face à une vraie châtaigne
GAP_PENALTY = -2.0         # saut d'extraction d'un côté

# --- Indice de confiance ----------------------------------------------------
# Calibré empiriquement en comparant la distribution réelle des écarts de
# taille (|z_T - z_B|) à celle d'un appariement aléatoire (mesurée par
# permutation à l'intérieur de chaque canal) :
#   - écart aléatoire   : σ = 1.41  (= √2, valeur théorique pour deux z-scores
#                         indépendants — le modèle est donc cohérent)
#   - écart d'une vraie paire : σ = 0.71
#   - proportion de paires correctes dans l'alignement : ~89 %
# `pair_confidence` renvoie la probabilité a posteriori qu'une paire soit
# correcte, sachant son écart de taille.
CONF_PRIOR = 0.886         # proportion estimée de paires correctes
CONF_SIGMA_MATCH = 0.707   # dispersion des écarts pour une vraie paire
CONF_SIGMA_RANDOM = 1.410  # dispersion des écarts pour un appariement aléatoire
SURE_THRESHOLD = 0.90      # au-dessus : paire marquée « sûre » (flag low_confidence)
# Seuil d'export de match.csv. 0.0 = toutes les paires effectivement alignées.
# Une revue visuelle a montré que les paires sous 0.90 restent majoritairement
# correctes : les exclure coûtait plus (paires perdues) que ça ne protégeait.
# `confidence` reste dans chataignes_matching.csv pour filtrer plus finement.
EXPORT_THRESHOLD = 0.0

MATCHING_COLUMNS = [
    "filename",
    "year",
    "run_id",
    "cam_num",
    "cam_position",
    "sample_num",
    "label",
    "chunk",
    "multiple",
    "area",
    "linked_filename",
    "linked_sample_num",
    "linked_label",
    "label_mismatch",
    "secondary_mismatch",
    "size_delta",
    "confidence",
    "low_confidence",
    "chataigne_id",
    "missing_pair",
]


def pair_confidence(size_delta):
    """Probabilité qu'une paire soit correcte, d'après son écart de taille (en σ).

    Rapport de vraisemblance entre deux hypothèses, chacune modélisée par une
    demi-normale : « vraie paire » (σ = CONF_SIGMA_MATCH) contre « appariement
    aléatoire » (σ = CONF_SIGMA_RANDOM), pondérées par CONF_PRIOR.

    C'est une estimation de population : elle dit quelle proportion de paires
    ayant cet écart est correcte, pas une certitude sur une paire donnée.
    """
    if size_delta is None or size_delta != size_delta:
        return 0.0
    d = float(size_delta)
    fm = np.exp(-(d ** 2) / (2 * CONF_SIGMA_MATCH ** 2)) / CONF_SIGMA_MATCH
    fr = np.exp(-(d ** 2) / (2 * CONF_SIGMA_RANDOM ** 2)) / CONF_SIGMA_RANDOM
    num = CONF_PRIOR * fm
    return round(float(num / (num + (1 - CONF_PRIOR) * fr)), 4)


def parse_filename(filename):
    m = FILENAME_PATTERN.match(filename)
    if not m:
        return None
    batch = m.group("batch")
    run_id = f"{m.group('year')}_{m.group('label')}" + (f"_{batch}" if batch else "")
    return {
        "filename": filename,
        "year": int(m.group("year")),
        "run_id": run_id,
        "cam_position": m.group("pos"),
        "cam_num": int(m.group("cam")),
        "sample_num": int(m.group("sample")),
    }


def load_samples_index():
    """Toutes les images de `labels_principal.csv`, avec leurs métadonnées et
    leur label — une ligne par frame extraite, quel que soit son contenu."""
    principal = pd.read_csv(LABELS_PRINCIPAL_CSV, dtype={"labeled_by": str})
    meta = pd.DataFrame(list(principal["filename"].apply(parse_filename)))
    principal = pd.concat(
        [principal[["filename", "label_principal"]].reset_index(drop=True), meta.drop(columns=["filename"])],
        axis=1,
    )
    return principal.sort_values(["run_id", "cam_position", "cam_num", "sample_num"]).reset_index(drop=True)


def load_tags_lookup():
    """dict filename -> (chunk: bool, multiple: bool)."""
    principal = pd.read_csv(LABELS_PRINCIPAL_CSV)
    return {
        row["filename"]: (bool(row["chunk"]), bool(row["multiple"]))
        for _, row in principal[["filename", "chunk", "multiple"]].iterrows()
    }


def load_area_lookup():
    """dict filename -> surface occupée par la châtaigne (voir extract_features.py).
    Retourne {} si le cache n'a pas encore été calculé."""
    if not os.path.exists(FEATURES_CSV):
        return {}
    df = pd.read_csv(FEATURES_CSV)
    return dict(zip(df["filename"], df["area"]))


def nearest_image(samples_index, run_id, cam_position, cam_num, target_sample_num):
    """Image la plus proche de target_sample_num pour cette caméra, ou None."""
    sub = samples_index[
        (samples_index["run_id"] == run_id)
        & (samples_index["cam_position"] == cam_position)
        & (samples_index["cam_num"] == cam_num)
    ]
    if sub.empty:
        return None
    idx = (sub["sample_num"] - target_sample_num).abs().idxmin()
    row = sub.loc[idx]
    return {
        "filename": row["filename"],
        "sample_num": int(row["sample_num"]),
        "label_principal": row["label_principal"],
    }


def available_channels(samples_index, run_id):
    """Numéros de canal ayant à la fois des images Top et Bottom pour ce run."""
    sub = samples_index[samples_index["run_id"] == run_id]
    tops = set(sub[sub["cam_position"] == "T"]["cam_num"])
    bottoms = set(sub[sub["cam_position"] == "B"]["cam_num"])
    return sorted(tops & bottoms)


def channel_sequence(samples_index, run_id, cam_position, cam_num, area_lookup):
    """Séquence ordonnée (par sample_num) des images d'une caméra, avec leur
    label, leurs tags et leur surface normalisée en z-score (calculée sur les
    seules images non-Vide, pour rendre les deux caméras comparables malgré
    leurs éclairages différents)."""
    sub = samples_index[
        (samples_index["run_id"] == run_id)
        & (samples_index["cam_position"] == cam_position)
        & (samples_index["cam_num"] == cam_num)
    ].sort_values("sample_num")

    seq = [
        {
            "filename": r["filename"],
            "sample_num": int(r["sample_num"]),
            "label": r["label_principal"],
            "area": float(area_lookup.get(r["filename"], float("nan"))),
        }
        for _, r in sub.iterrows()
    ]

    real_areas = [x["area"] for x in seq if x["label"] != "Vide" and not np.isnan(x["area"])]
    if real_areas:
        mu, sd = float(np.mean(real_areas)), float(np.std(real_areas)) or 1.0
    else:
        mu, sd = 0.0, 1.0
    for x in seq:
        x["z"] = 0.0 if np.isnan(x["area"]) else (x["area"] - mu) / sd
    return seq


def _pair_score(a, b, use_area):
    a_vide, b_vide = a["label"] == "Vide", b["label"] == "Vide"
    if a_vide and b_vide:
        return SCORE_VIDE_MATCH
    if a_vide != b_vide:
        return SCORE_VIDE_VS_REAL
    if not use_area:
        return SCORE_MATCH
    return SCORE_MATCH - SCORE_SIZE_WEIGHT * abs(a["z"] - b["z"])


def align_channel(top_seq, bottom_seq, use_area=True, gap=GAP_PENALTY):
    """Alignement Needleman-Wunsch à extrémités libres entre les deux séquences.

    Les extrémités libres absorbent le démarrage/arrêt asynchrone des vidéos
    (aucune pénalité pour les images de début/fin sans contrepartie). Les gaps
    internes représentent les sauts d'extraction.

    Retourne une liste de dicts {top, bottom} dans l'ordre chronologique ;
    `top` ou `bottom` vaut None là où un saut a été détecté.
    """
    n, m = len(top_seq), len(bottom_seq)
    if n == 0 or m == 0:
        return [{"top": t, "bottom": None} for t in top_seq] + [
            {"top": None, "bottom": b} for b in bottom_seq
        ]

    score = np.zeros((n + 1, m + 1))
    ptr = np.zeros((n + 1, m + 1), dtype=np.int8)  # 0=diag, 1=gap bottom, 2=gap top
    ptr[0, 1:] = 2
    ptr[1:, 0] = 1

    for i in range(1, n + 1):
        a = top_seq[i - 1]
        prev, cur = score[i - 1], score[i]
        prow = ptr[i]
        for j in range(1, m + 1):
            d = prev[j - 1] + _pair_score(a, bottom_seq[j - 1], use_area)
            u = prev[j] + gap
            lt = cur[j - 1] + gap
            if d >= u and d >= lt:
                cur[j] = d
                prow[j] = 0
            elif u >= lt:
                cur[j] = u
                prow[j] = 1
            else:
                cur[j] = lt
                prow[j] = 2

    # extrémités libres : on démarre la remontée au meilleur score du bord
    best_i, best_j, best = n, m, score[n, m]
    for j in range(m + 1):
        if score[n, j] > best:
            best, best_i, best_j = score[n, j], n, j
    for i in range(n + 1):
        if score[i, m] > best:
            best, best_i, best_j = score[i, m], i, m

    pairs = []
    i, j = n, m
    while i > best_i:
        pairs.append({"top": top_seq[i - 1], "bottom": None})
        i -= 1
    while j > best_j:
        pairs.append({"top": None, "bottom": bottom_seq[j - 1]})
        j -= 1
    while i > 0 and j > 0:
        p = ptr[i, j]
        if p == 0:
            pairs.append({"top": top_seq[i - 1], "bottom": bottom_seq[j - 1]})
            i -= 1
            j -= 1
        elif p == 1:
            pairs.append({"top": top_seq[i - 1], "bottom": None})
            i -= 1
        else:
            pairs.append({"top": None, "bottom": bottom_seq[j - 1]})
            j -= 1
    while i > 0:
        pairs.append({"top": top_seq[i - 1], "bottom": None})
        i -= 1
    while j > 0:
        pairs.append({"top": None, "bottom": bottom_seq[j - 1]})
        j -= 1
    return pairs[::-1]


def build_channel_rows(run_id, year, cam_num, pairs, tags_lookup):
    """Une ligne par image (Top et Bottom séparément). Les paires où les deux
    côtés sont Vide sont ignorées : elles ne correspondent à aucune châtaigne."""
    rows = []
    index = 0
    for p in pairs:
        top, bottom = p["top"], p["bottom"]
        top_vide = top is None or top["label"] == "Vide"
        bottom_vide = bottom is None or bottom["label"] == "Vide"
        if top_vide and bottom_vide:
            continue  # rien à apparier des deux côtés

        index += 1
        chataigne_id = f"{run_id}_cam{cam_num}_{index:03d}"

        # Un côté Vide ou absent = pas de contrepartie réelle pour cette châtaigne
        top_real = top if not top_vide else None
        bottom_real = bottom if not bottom_vide else None
        missing_pair = top_real is None or bottom_real is None

        top_label = top_real["label"] if top_real else ""
        bottom_label = bottom_real["label"] if bottom_real else ""
        mismatch = (not missing_pair) and top_label != bottom_label

        t_chunk, t_mult = tags_lookup.get(top_real["filename"], (False, False)) if top_real else (False, False)
        b_chunk, b_mult = tags_lookup.get(bottom_real["filename"], (False, False)) if bottom_real else (False, False)
        secondary_mismatch = (not missing_pair) and (t_chunk != b_chunk or t_mult != b_mult)

        if missing_pair:
            size_delta = ""
            confidence = ""
            low_confidence = False
        else:
            size_delta = round(abs(top_real["z"] - bottom_real["z"]), 3)
            confidence = pair_confidence(size_delta)
            low_confidence = confidence < SURE_THRESHOLD

        if top_real is not None:
            rows.append(
                {
                    "filename": top_real["filename"],
                    "year": year,
                    "run_id": run_id,
                    "cam_num": cam_num,
                    "cam_position": "T",
                    "sample_num": top_real["sample_num"],
                    "label": top_label,
                    "chunk": t_chunk,
                    "multiple": t_mult,
                    "area": round(top_real["area"], 5),
                    "linked_filename": bottom_real["filename"] if bottom_real else "",
                    "linked_sample_num": bottom_real["sample_num"] if bottom_real else "",
                    "linked_label": bottom_label,
                    "label_mismatch": mismatch,
                    "secondary_mismatch": secondary_mismatch,
                    "size_delta": size_delta,
                    "confidence": confidence,
                    "low_confidence": low_confidence,
                    "chataigne_id": chataigne_id,
                    "missing_pair": missing_pair,
                }
            )
        if bottom_real is not None:
            rows.append(
                {
                    "filename": bottom_real["filename"],
                    "year": year,
                    "run_id": run_id,
                    "cam_num": cam_num,
                    "cam_position": "B",
                    "sample_num": bottom_real["sample_num"],
                    "label": bottom_label,
                    "chunk": b_chunk,
                    "multiple": b_mult,
                    "area": round(bottom_real["area"], 5),
                    "linked_filename": top_real["filename"] if top_real else "",
                    "linked_sample_num": top_real["sample_num"] if top_real else "",
                    "linked_label": top_label,
                    "label_mismatch": mismatch,
                    "secondary_mismatch": secondary_mismatch,
                    "size_delta": size_delta,
                    "confidence": confidence,
                    "low_confidence": low_confidence,
                    "chataigne_id": chataigne_id,
                    "missing_pair": missing_pair,
                }
            )
    return rows


def load_matching_csv():
    if os.path.exists(MATCHING_CSV):
        return pd.read_csv(MATCHING_CSV)
    return pd.DataFrame(columns=MATCHING_COLUMNS)


def reset_matching_csv():
    if os.path.exists(MATCHING_CSV):
        os.remove(MATCHING_CSV)


def save_channel_rows(run_id, cam_num, rows):
    """Remplace les lignes existantes pour (run_id, cam_num) par les nouvelles."""
    df = load_matching_csv()
    df = df[~((df["run_id"] == run_id) & (df["cam_num"] == cam_num))]
    new_df = pd.DataFrame(rows, columns=MATCHING_COLUMNS)
    df = pd.concat([df, new_df], ignore_index=True)
    df = df.sort_values(["run_id", "cam_num", "chataigne_id"]).reset_index(drop=True)
    df = df[MATCHING_COLUMNS]
    df.to_csv(MATCHING_CSV, index=False)
    return df


def align_and_save_all(samples_index=None, tags_lookup=None, area_lookup=None, progress=None):
    """Réaligne tous les runs/canaux et réécrit chataignes_matching.csv en
    entier. Retourne un résumé par run/canal."""
    samples_index = samples_index if samples_index is not None else load_samples_index()
    tags_lookup = tags_lookup if tags_lookup is not None else load_tags_lookup()
    area_lookup = area_lookup if area_lookup is not None else load_area_lookup()
    use_area = bool(area_lookup)

    all_rows = []
    summary = []
    for run_id in sorted(samples_index["run_id"].unique()):
        year = int(samples_index[samples_index["run_id"] == run_id]["year"].iloc[0])
        for cam_num in available_channels(samples_index, run_id):
            if progress:
                progress(run_id, cam_num)
            top_seq = channel_sequence(samples_index, run_id, "T", cam_num, area_lookup)
            bottom_seq = channel_sequence(samples_index, run_id, "B", cam_num, area_lookup)
            pairs = align_channel(top_seq, bottom_seq, use_area=use_area)
            rows = build_channel_rows(run_id, year, cam_num, pairs, tags_lookup)
            all_rows.extend(rows)

            by_id = {}
            for r in rows:
                by_id[r["chataigne_id"]] = r
            n = len(by_id)
            missing = sum(1 for r in by_id.values() if r["missing_pair"])
            low = sum(1 for r in by_id.values() if r["low_confidence"])
            summary.append(
                {
                    "run_id": run_id,
                    "cam_num": cam_num,
                    "chataignes": n,
                    "appariées": n - missing,
                    "missing_pair": missing,
                    "low_confidence": low,
                }
            )

    df = pd.DataFrame(all_rows, columns=MATCHING_COLUMNS)
    df = df.sort_values(["run_id", "cam_num", "chataigne_id"]).reset_index(drop=True)
    df.to_csv(MATCHING_CSV, index=False)
    return summary


def export_match_csv(threshold=None):
    """Écrit `match.csv` : une paire par ligne, deux colonnes seulement
    (`top_filename`, `bottom_filename`).

    Sont retenues toutes les châtaignes effectivement appariées des deux côtés
    dont la `confidence` atteint `threshold` (EXPORT_THRESHOLD = 0.0 par
    défaut, soit l'ensemble des paires alignées). Les châtaignes `missing_pair`
    sont exclues : elles n'ont pas de contrepartie.

    Les tags `chunk`/`multiple` n'entrent PAS dans ce filtre : ils dépendent de
    l'angle de vue et n'indiquent pas qu'une paire est fausse.

    Retourne (nombre de paires écrites, nombre total de châtaignes).
    """
    threshold = EXPORT_THRESHOLD if threshold is None else threshold
    df = load_matching_csv()
    if df.empty:
        pd.DataFrame(columns=["top_filename", "bottom_filename"]).to_csv(MATCH_CSV, index=False)
        return 0, 0

    total = df["chataigne_id"].nunique()
    conf = pd.to_numeric(df["confidence"], errors="coerce")
    sure = df[(~df["missing_pair"]) & (conf >= threshold)]

    tops = sure[sure["cam_position"] == "T"][["chataigne_id", "filename", "linked_filename"]]
    out = pd.DataFrame(
        {"top_filename": tops["filename"].values, "bottom_filename": tops["linked_filename"].values}
    )
    out = out[(out["top_filename"] != "") & (out["bottom_filename"] != "")]
    out = out.drop_duplicates().sort_values("top_filename").reset_index(drop=True)
    out.to_csv(MATCH_CSV, index=False)
    return len(out), total


def update_label(filename, new_label, labeled_by):
    """Corrige label_principal dans labels_principal.csv, puis répercute le
    nouveau label dans chataignes_matching.csv (image et image liée)."""
    principal = pd.read_csv(LABELS_PRINCIPAL_CSV, dtype={"labeled_by": str})
    principal["labeled_by"] = principal["labeled_by"].fillna("")
    mask = principal["filename"] == filename
    if not mask.any():
        raise ValueError(f"Image inconnue dans labels_principal.csv : {filename}")
    principal.loc[mask, "label_principal"] = new_label
    principal.loc[mask, "reviewed"] = True
    principal.loc[mask, "labeled_by"] = labeled_by
    principal.to_csv(LABELS_PRINCIPAL_CSV, index=False)

    matching = load_matching_csv()
    if matching.empty:
        return
    matching.loc[matching["filename"] == filename, "label"] = new_label
    matching.loc[matching["linked_filename"] == filename, "linked_label"] = new_label
    affected = (matching["filename"] == filename) | (matching["linked_filename"] == filename)
    matching.loc[affected, "label_mismatch"] = (
        matching.loc[affected, "label"] != matching.loc[affected, "linked_label"]
    )
    matching = matching[MATCHING_COLUMNS]
    matching.to_csv(MATCHING_CSV, index=False)


def update_channel_partner(chataigne_id, new_partner_filename, samples_index, tags_lookup):
    """Change manuellement l'image liée à une châtaigne."""
    df = load_matching_csv()
    group = df[df["chataigne_id"] == chataigne_id]
    if group.empty:
        raise ValueError(f"Châtaigne inconnue : {chataigne_id}")
    ref = group.iloc[0]
    run_id, cam_num, year = ref["run_id"], int(ref["cam_num"]), int(ref["year"])

    match = samples_index[samples_index["filename"] == new_partner_filename]
    if match.empty:
        raise ValueError(f"Image inconnue : {new_partner_filename}")
    partner = match.iloc[0]
    partner_pos = partner["cam_position"]
    own_pos = "T" if partner_pos == "B" else "B"

    own_rows = group[group["cam_position"] == own_pos]
    if own_rows.empty:
        raise ValueError(f"Pas d'image {own_pos} pour {chataigne_id}")
    own = own_rows.iloc[0]

    own_chunk, own_mult = tags_lookup.get(own["filename"], (False, False))
    p_chunk, p_mult = tags_lookup.get(new_partner_filename, (False, False))
    mismatch = own["label"] != partner["label_principal"]
    secondary_mismatch = own_chunk != p_chunk or own_mult != p_mult

    area_lookup = load_area_lookup()
    partner_area = area_lookup.get(new_partner_filename, float("nan"))

    df = df[df["chataigne_id"] != chataigne_id]
    new_rows = [
        {
            "filename": own["filename"], "year": year, "run_id": run_id, "cam_num": cam_num,
            "cam_position": own_pos, "sample_num": own["sample_num"], "label": own["label"],
            "chunk": own_chunk, "multiple": own_mult, "area": own["area"],
            "linked_filename": new_partner_filename,
            "linked_sample_num": int(partner["sample_num"]),
            "linked_label": partner["label_principal"],
            "label_mismatch": mismatch, "secondary_mismatch": secondary_mismatch,
            "size_delta": "", "confidence": "", "low_confidence": False,
            "chataigne_id": chataigne_id, "missing_pair": False,
        },
        {
            "filename": new_partner_filename, "year": year, "run_id": run_id, "cam_num": cam_num,
            "cam_position": partner_pos, "sample_num": int(partner["sample_num"]),
            "label": partner["label_principal"], "chunk": p_chunk, "multiple": p_mult,
            "area": round(partner_area, 5) if partner_area == partner_area else "",
            "linked_filename": own["filename"], "linked_sample_num": own["sample_num"],
            "linked_label": own["label"],
            "label_mismatch": mismatch, "secondary_mismatch": secondary_mismatch,
            "size_delta": "", "confidence": "", "low_confidence": False,
            "chataigne_id": chataigne_id, "missing_pair": False,
        },
    ]
    df = pd.concat([df, pd.DataFrame(new_rows, columns=MATCHING_COLUMNS)], ignore_index=True)
    df = df.sort_values(["run_id", "cam_num", "chataigne_id"]).reset_index(drop=True)
    df = df[MATCHING_COLUMNS]
    df.to_csv(MATCHING_CSV, index=False)
    return new_rows
