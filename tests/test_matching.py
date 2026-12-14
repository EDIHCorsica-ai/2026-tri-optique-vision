"""Appariement Haut/Bas : alignement Needleman-Wunsch, confiance, lignes exportées."""

import math

import numpy as np

import build_labels_csv
import chataigne_matching as cm
from conftest import make_channel, observe


def test_filenames_are_parsed_with_and_without_batch():
    meta = cm.parse_filename("2025_NON_Conforme_2_Cam_T_4_17.jpg")
    assert meta == {"filename": "2025_NON_Conforme_2_Cam_T_4_17.jpg", "year": 2025,
                    "run_id": "2025_NON_Conforme_2", "cam_position": "T", "cam_num": 4, "sample_num": 17}
    assert cm.parse_filename("2026_PIETRA_Cam_B_6_3.jpg")["run_id"] == "2026_PIETRA"
    assert cm.parse_filename("photo.jpg") is None

    row = build_labels_csv.parse_filename("2025_NON_Conforme_2_Cam_B_1_0.jpg")
    assert row["label_filename"] == "NON Conforme"
    assert (row["cam_position"], row["cam_num"], row["sample_num"]) == ("B", 1, 0)


def test_alignment_recovers_pairs_despite_invisible_extraction_gaps():
    rng = np.random.default_rng(1)
    truth = make_channel(rng, 60, "Conforme")
    # Démarrage asynchrone (les 3 premiers opercules manquent côté B) et deux sauts internes.
    top = observe(truth, "T", drop={20}, noise=0.05, rng=rng)
    bot = observe(truth, "B", drop={0, 1, 2, 41}, noise=0.05, rng=rng)

    pairs = cm.align_channel(top, bot)

    both = [p for p in pairs if p["top"] and p["bottom"]]
    real = [p for p in both if p["top"]["label"] != "Vide"]
    correct = sum(p["top"]["truth"] == p["bottom"]["truth"] for p in real)
    assert correct / len(real) > 0.95, f"{correct}/{len(real)} fruits correctement appariés"
    # Chaque image apparaît exactement une fois, dans l'ordre.
    assert [p["top"]["sample_num"] for p in pairs if p["top"]] == list(range(len(top)))
    assert [p["bottom"]["sample_num"] for p in pairs if p["bottom"]] == list(range(len(bot)))


def test_alignment_with_an_empty_side_keeps_every_image():
    seq = [{"filename": "a", "label": "Conforme", "z": 0.0}]
    assert cm.align_channel(seq, []) == [{"top": seq[0], "bottom": None}]
    assert cm.align_channel([], seq) == [{"top": None, "bottom": seq[0]}]


def test_confidence_decreases_with_size_gap_and_is_capped():
    values = [cm.pair_confidence(d) for d in (0.0, 0.5, 1.0, 2.0, 3.0)]
    assert values == sorted(values, reverse=True)
    assert 0.93 < values[0] < 0.95, "même une paire de tailles identiques reste incertaine"
    assert cm.pair_confidence(float("nan")) == 0.0
    assert cm.pair_confidence(None) == 0.0


def test_channel_rows_skip_empty_pairs_and_flag_missing_partners():
    def img(name, label, z=0.0):
        return {"filename": name, "sample_num": 0, "label": label, "area": z, "z": z}

    pairs = [
        {"top": img("t0", "Vide"), "bottom": img("b0", "Vide")},           # opercule vide : ignoré
        {"top": img("t1", "PIETRA", 0.2), "bottom": img("b1", "PIETRA", 0.1)},
        {"top": img("t2", "PIETRA"), "bottom": None},                      # saut côté B
        {"top": img("t3", "Vide"), "bottom": img("b3", "PIETRA")},         # pas de contrepartie réelle
    ]
    rows = cm.build_channel_rows("2025_PIETRA", 2025, 1, pairs, {"t1": (True, False)})

    assert [r["filename"] for r in rows] == ["t1", "b1", "t2", "b3"]
    t1, b1, t2, b3 = rows
    assert t1["chataigne_id"] == b1["chataigne_id"] == "2025_PIETRA_cam1_001"
    assert t1["linked_filename"] == "b1" and b1["linked_filename"] == "t1"
    assert not t1["missing_pair"] and math.isclose(t1["size_delta"], 0.1)
    assert t1["secondary_mismatch"], "tag chunk présent d'un seul côté"
    assert t2["missing_pair"] and b3["missing_pair"]
    assert t2["confidence"] == "" and not t2["low_confidence"]
