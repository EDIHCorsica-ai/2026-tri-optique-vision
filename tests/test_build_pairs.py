"""Table à l'échelle du fruit et découpages figés (training/build_pairs.py)."""

import pandas as pd
import pytest

import build_pairs as bp
from conftest import synthetic_matching


def test_pairs_table_has_one_row_per_fruit(matching_df):
    pairs = bp.build_pairs_table(matching_df)
    assert pairs["chataigne_id"].is_unique
    assert pairs["n_views"].sum() == len(matching_df)
    assert (pairs.loc[pairs.paired, ["filename_top", "filename_bottom"]].notna()).all().all()
    assert pairs.loc[~pairs.paired, "missing_pair"].all()


def test_label_mismatch_between_views_is_refused(matching_df):
    broken = matching_df.copy()
    broken.loc[broken.index[0], "label_mismatch"] = True
    with pytest.raises(AssertionError, match="labels divergents"):
        bp.build_pairs_table(broken)


def test_build_exports_both_protocols_without_leak(matching_df):
    pairs, splits = bp.build(matching_df)
    assert list(pairs.columns) == bp.EXPORT_COLS
    assert list(splits.columns) == bp.SPLIT_COLS + bp.PROTOCOLS
    assert set(pairs["label_idx"]) == {0, 1, 2}
    for p in bp.PROTOCOLS:
        assert set(splits[p]) == {"train", "val", "test"}
        bp.check_no_leak(splits, p)


def test_inter_campaign_protocol_tests_on_unseen_harvest(matching_df):
    _, splits = bp.build(matching_df)
    test = splits[splits["A1_test2026"] == "test"]
    rest = splits[splits["A1_test2026"] != "test"]
    assert (test["year"] == bp.TEST_YEAR).all()
    assert (rest["year"] != bp.TEST_YEAR).all()


def test_random_protocol_is_stratified_70_15_15(matching_df):
    _, splits = bp.build(matching_df)
    for _, g in splits.groupby("label"):
        share = g["B_random"].value_counts(normalize=True)
        assert abs(share["train"] - 0.70) < 0.03
        assert abs(share["val"] - 0.15) < 0.03


def test_splits_are_deterministic():
    a = bp.build(synthetic_matching(seed=3))[1]
    b = bp.build(synthetic_matching(seed=3))[1]
    pd.testing.assert_frame_equal(a, b)


def test_leak_check_catches_an_image_in_two_subsets(matching_df):
    _, splits = bp.build(matching_df)
    leaked = splits.copy()
    i_train = leaked.index[leaked["B_random"] == "train"][0]
    i_test = leaked.index[leaked["B_random"] == "test"][0]
    leaked.loc[i_test, "filename_top"] = leaked.loc[i_train, "filename_top"]
    with pytest.raises(AssertionError, match="deux sous-ensembles"):
        bp.check_no_leak(leaked, "B_random")
