"""Tests for src/seed_table.py: a small hand-made train table."""
import math

import pandas as pd
import pytest

from src import features, seed_table

LET7A = "TGAGGTAGTAGGTTGTATAGTT"  # seed nt 2-8 = GAGGTAG, see tests/test_features.py


def site(core, left=10):
    """A 50-nt site made of G (never part of a let-7a pattern) with the core at index `left`."""
    return "G" * left + core + "G" * (50 - left - len(core))


def make_train():
    rows = [
        (LET7A, site("CTACCTCA"), 1),      # 8mer
        (LET7A, site("CTACCTCA", 20), 0),  # 8mer
        (LET7A, site("TACCTCG"), 1),       # 6mer
        (LET7A, site(""), 0),              # none
        (LET7A, site(""), 0),              # none
        (LET7A, site(""), 1),              # none
    ]
    return pd.DataFrame(rows, columns=["noncodingRNA", "gene", "label"])


def test_counts_and_shares():
    table = seed_table.build_table(make_train()).set_index("strongest_seed_match")
    assert list(table.index) == features.SEED_TYPES + ["none", "ALL_train"]

    assert table.loc["8mer", ["pairs", "label_1", "label_0"]].tolist() == [2, 1, 1]
    assert table.loc["8mer", "share_label_1"] == pytest.approx(0.5)
    assert table.loc["8mer", "share_of_all_pairs"] == pytest.approx(2 / 6)

    assert table.loc["6mer", ["pairs", "label_1", "label_0"]].tolist() == [1, 1, 0]
    assert table.loc["none", ["pairs", "label_1", "label_0"]].tolist() == [3, 1, 2]
    assert table.loc["none", "share_label_1"] == pytest.approx(1 / 3)

    assert table.loc["ALL_train", ["pairs", "label_1", "label_0"]].tolist() == [6, 3, 3]
    assert table.loc["ALL_train", "share_label_1"] == pytest.approx(0.5)


def test_a_type_with_no_pairs_has_no_share():
    table = seed_table.build_table(make_train()).set_index("strongest_seed_match")
    assert table.loc["7mer_m8", "pairs"] == 0
    assert math.isnan(table.loc["7mer_m8", "share_label_1"])


def test_every_pair_is_in_exactly_one_row():
    table = seed_table.build_table(make_train())
    assert table["pairs"].iloc[:-1].sum() == table["pairs"].iloc[-1] == 6
