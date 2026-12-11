"""Tests for src/grouped_cv.py: small hand-made tables, all offline.

The expected values follow from how the sites are built (shifted by a known number of nt, a known number of
changed letters) and are worked out by hand in the comments. `similar_sites` is also compared with a slow,
letter-by-letter reference that uses only whole numbers.
"""
import random

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

from src import grouped_cv, run_trees

# 79 letters, written by hand. Cut at different starts, it gives sites that are shifted copies of each other.
BASE = ("GATTACAGGC" "TCATCGGTAA" "CCTGAGTCCA" "TGCTTAGCGA" "TCAAGGTCTA" "GCTTGACCGT" "ATGCAAGTCC" "GAGGTTCAC")
S0 = BASE[0:50]


def site_at(start):
    """The 50-nt site that starts at `start` of BASE (so site_at(3) is S0 moved 3 nt)."""
    return BASE[start:start + 50]


def mutate(sequence, positions):
    letters = list(sequence)
    for position in positions:
        letters[position] = "ACGT"[("ACGT".index(letters[position]) + 1) % 4]
    return "".join(letters)


def reference_similar(sites_a, sites_b, max_shift=5, min_overlap=45):
    """Slow and simple: every shift, letter by letter; 'more than 90%' as equal * 10 > 9 * overlap (whole numbers)."""
    result = []
    for x in sites_a:
        row = []
        for y in sites_b:
            found = False
            for shift in range(-max_shift, max_shift + 1):
                if shift >= 0:
                    left, right = x[shift:], y[:len(y) - shift]
                else:
                    left, right = x[:len(x) + shift], y[-shift:]
                overlap = len(left)
                if overlap < min_overlap:
                    continue
                equal = sum(p == q for p, q in zip(left, right))
                if equal * 10 > 9 * overlap:
                    found = True
            row.append(found)
        result.append(row)
    return np.array(result)


def test_base_is_long_enough():
    assert len(BASE) == 79 and len(S0) == 50 and len(site_at(29)) == 50


# ---------- the constants are what the NOTES entry says ----------

def test_similarity_parameters():
    assert grouped_cv.IDENTITY == 0.90       # the miRBench paper (as read by Vasilis)
    assert grouped_cv.MAX_SHIFT == 5         # ours
    assert grouped_cv.MIN_OVERLAP == 45      # ours


# ---------- one_hot ----------

def test_one_hot_by_hand():
    table = grouped_cv.one_hot(["ACGT", "TTGA"])
    assert table.shape == (2, 4, 4)
    assert table[0].tolist() == [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    assert table[1].tolist() == [[0, 0, 0, 1], [0, 0, 0, 1], [0, 0, 1, 0], [1, 0, 0, 0]]


@pytest.mark.parametrize("bad", [["ACGT", "ACG"], ["ACGN", "ACGT"], ["ACGU", "ACGT"], ["acgt"], ["ACGÄ"], []])
def test_one_hot_refuses_bad_sequences(bad):
    with pytest.raises(ValueError):
        grouped_cv.one_hot(bad)


# ---------- similar sites ----------

def test_shifted_sites_are_similar_up_to_5_nt_with_an_overlap_of_45():
    # starts 0, 3, 5, 6 of BASE: the sites are shifted copies, so the letters of the overlap are all equal.
    # Similar when the start differs by at most 5 nt (overlap >= 45): all pairs except the starts 0 and 6.
    sites = [site_at(0), site_at(3), site_at(5), site_at(6)]
    expected = np.ones((4, 4), dtype=bool)
    expected[0, 3] = expected[3, 0] = False
    assert (grouped_cv.similar_sites(sites, sites) == expected).all()


def test_unrelated_sites_are_not_similar_and_a_site_is_similar_to_itself():
    sites = [site_at(0), site_at(20), site_at(29)]    # the starts differ by 20 or more
    assert (grouped_cv.similar_sites(sites, sites) == np.eye(3, dtype=bool)).all()


@pytest.mark.parametrize("changed, similar", [
    # same place (50 positions): more than 90% = at least 46 equal = at most 4 changed. 45 of 50 is exactly 90%: no.
    (4, True), (5, False),
])
def test_identity_must_be_more_than_90_percent_without_a_shift(changed, similar):
    other = mutate(S0, [3, 13, 23, 33, 43][:changed])
    assert grouped_cv.similar_sites([S0], [other])[0, 0] == similar


@pytest.mark.parametrize("start, changed, similar", [
    # shifted 3 nt: overlap 47, more than 90% = at least 43 equal = at most 4 changed (5 changed: 42/47 = 89.4%)
    (3, 4, True), (3, 5, False),
    # shifted 5 nt: overlap 45, at least 41 equal = at most 4 changed (5 changed: 40/45 = 88.9%)
    (5, 4, True), (5, 5, False),
])
def test_identity_is_measured_on_the_overlap(start, changed, similar):
    other = mutate(site_at(start), [2, 12, 22, 32, 40][:changed])    # all positions are inside the overlap
    assert grouped_cv.similar_sites([S0], [other])[0, 0] == similar
    assert grouped_cv.similar_sites([other], [S0])[0, 0] == similar   # and the other way round


def test_similar_sites_is_symmetric_and_has_one_row_per_site_of_the_first_list():
    first = [S0, site_at(3), site_at(20)]
    second = [site_at(6), S0]
    forward = grouped_cv.similar_sites(first, second)
    assert forward.shape == (3, 2)
    assert (forward == grouped_cv.similar_sites(second, first).T).all()
    assert forward.tolist() == [[False, True], [True, True], [False, False]]   # starts 0,3,20 against 6,0


def test_similar_sites_needs_equal_lengths_and_a_possible_overlap():
    with pytest.raises(ValueError):
        grouped_cv.similar_sites(["ACGT" * 12], ["ACGT" * 13])
    with pytest.raises(ValueError):
        grouped_cv.similar_sites([S0], [S0], min_overlap=51)


def test_similar_sites_agrees_with_the_slow_reference_on_many_borderline_pairs():
    rng = random.Random(3)
    sites = []
    for _ in range(5):
        long_sequence = "".join(rng.choice("ACGT") for _ in range(120))
        for _ in range(8):
            start = rng.randint(0, 9)                                 # shifts of 0 to 9 nt between the copies
            changed = rng.sample(range(50), rng.randint(0, 8))        # 0 to 8 changed letters
            sites.append(mutate(long_sequence[start:start + 50], changed))
    sites += ["".join(rng.choice("ACGT") for _ in range(50)) for _ in range(10)]
    expected = reference_similar(sites, sites)
    assert expected.sum() > len(sites) and not expected.all()        # the test has both kinds of pairs
    assert (grouped_cv.similar_sites(sites, sites) == expected).all()
    assert (grouped_cv.similar_sites(sites[:25], sites[25:]) == reference_similar(sites[:25], sites[25:])).all()


# ---------- the groups ----------

def test_group_ids_join_similar_sites_also_through_a_chain():
    a = S0
    b = mutate(a, [2, 12, 22, 32])           # 4 changed: similar to a
    c = mutate(b, [7, 17, 27, 37])           # 4 other changed: similar to b, but 8 changed (84%) against a
    other = site_at(20)
    matrix = grouped_cv.similar_sites([a, b, c], [a, b, c])
    assert matrix.tolist() == [[True, True, False], [True, True, True], [False, True, True]]
    ids = grouped_cv.site_group_ids(pd.Series([a, other, b, a, c, other]))
    assert ids[[0, 2, 3, 4]].nunique() == 1          # a, b, a, c: one group
    assert ids[[1, 5]].nunique() == 1                 # the two `other`
    assert ids[0] != ids[1]
    assert sorted(ids.unique()) == [0, 1]


def test_group_numbers_do_not_depend_on_the_order_of_the_rows():
    sites = [S0, site_at(3), site_at(20), site_at(29), S0, site_at(20)]
    order = [4, 2, 0, 5, 1, 3]
    first = grouped_cv.site_group_ids(pd.Series(sites))
    second = grouped_cv.site_group_ids(pd.Series([sites[i] for i in order]))
    assert second.tolist() == [first[i] for i in order]


def test_exact_group_ids_are_the_rank_of_the_sorted_values():
    ids = grouped_cv.exact_group_ids(pd.Series(["b", "a", "b", "c"]))
    assert ids.tolist() == [1, 0, 1, 2]
    again = grouped_cv.exact_group_ids(pd.Series(["c", "b", "a", "b"]))
    assert again.tolist() == [2, 1, 0, 1]


def test_overlap_table_by_hand():
    s0, s3, s20 = site_at(0), site_at(3), site_at(20)       # s3 is s0 moved 3 nt (similar), s20 is unrelated
    table = pd.DataFrame({
        "noncodingRNA": ["M1", "M1", "M2", "M2", "M3", "M3"],
        "gene":         [s0,   s3,   s0,   s20,  s20,  s3],
    })
    splits = {"toy": [(np.array([0, 3]), np.array([1, 2, 4, 5]))]}   # fit rows 0, 3 (sites s0, s20; miRNAs M1, M2)
    # held row 1: site s3 (not identical, similar to s0), miRNA M1 in fit
    # held row 2: site s0 (identical), miRNA M2 in fit
    # held row 4: site s20 (identical), miRNA M3 not in fit
    # held row 5: site s3 (similar to s0), miRNA M3 not in fit
    row = grouped_cv.overlap_table(table, splits).iloc[0]
    assert (row["held_rows"], row["identical_site_in_fit"], row["similar_site_in_fit"], row["same_mirna_in_fit"]) == (4, 2, 4, 2)


def test_every_scheme_removes_what_it_groups_by(grouped_table):
    splits = {scheme: grouped_cv.make_splits(scheme, grouped_table) for scheme in grouped_cv.SCHEMES}
    overlap = grouped_cv.overlap_table(grouped_table, splits).set_index("scheme")
    assert (overlap["held_rows"] == len(grouped_table)).all()
    assert overlap.loc["normal", "identical_site_in_fit"] > 0 and overlap.loc["normal", "same_mirna_in_fit"] > 0
    assert overlap.loc["site", ["identical_site_in_fit", "similar_site_in_fit"]].tolist() == [0, 0]
    assert overlap.loc["site_exact", "identical_site_in_fit"] == 0
    assert overlap.loc["mirna", "same_mirna_in_fit"] == 0
    assert overlap.loc["mirna", "identical_site_in_fit"] > 0      # the miRNA scheme does not group by site


def test_describe_groups_by_hand():
    # sizes 3, 1, 2 -> 3 groups, 6 rows, 1 group of one row, 5 rows in the larger groups, the largest has 3
    assert grouped_cv.describe_groups([0, 0, 0, 1, 2, 2]) == {
        "groups": 3, "rows": 6, "singleton_groups": 1, "rows_in_larger_groups": 5, "largest_group_rows": 3}


def test_group_ids_of_the_schemes(grouped_table):
    assert grouped_cv.group_ids("site_exact", grouped_table).nunique() == grouped_table["gene"].nunique()
    assert grouped_cv.group_ids("mirna", grouped_table).nunique() == 7
    # 7 miRNAs x 7 sites = 49 different sites; the two similar pairs make it 47 groups of similar sites
    assert grouped_table["gene"].nunique() == 49
    assert grouped_cv.group_ids("site", grouped_table).nunique() == 47
    with pytest.raises(ValueError):
        grouped_cv.group_ids("normal", grouped_table)


# ---------- the splits ----------

@pytest.mark.parametrize("scheme", grouped_cv.SCHEMES)
def test_every_row_is_held_out_once_and_no_group_is_split(scheme, grouped_table):
    splits = grouped_cv.make_splits(scheme, grouped_table)
    assert len(splits) == 5
    held_all = np.concatenate([held for _fit, held in splits])
    assert sorted(held_all) == list(range(len(grouped_table)))
    for fit, held in splits:
        assert set(fit).isdisjoint(held) and len(fit) + len(held) == len(grouped_table)
        assert set(grouped_table["label"].iloc[held]) == {0, 1}      # both labels in every held-out part
    if scheme in grouped_cv.GROUPED_SCHEMES:
        ids = grouped_cv.group_ids(scheme, grouped_table).to_numpy()
        for fit, held in splits:
            assert set(ids[fit]).isdisjoint(ids[held])


@pytest.mark.parametrize("scheme", grouped_cv.SCHEMES)
def test_the_splits_are_repeatable(scheme, grouped_table):
    first = grouped_cv.make_splits(scheme, grouped_table)
    second = grouped_cv.make_splits(scheme, grouped_table)
    assert [held.tolist() for _f, held in first] == [held.tolist() for _f, held in second]


def test_similar_sites_are_never_split_by_the_site_scheme(grouped_table, planted_similar_sites):
    splits = grouped_cv.make_splits("site", grouped_table)
    for site_a, site_b in planted_similar_sites:
        for _fit, held in splits:
            held_sites = set(grouped_table["gene"].iloc[held])
            assert (site_a in held_sites) == (site_b in held_sites)


def test_the_folds_do_not_depend_on_the_order_of_the_rows(grouped_table):
    # the same rows (named by their pair of miRNA and site) are held out together, whatever the order of the table
    shuffled = grouped_table.sample(frac=1, random_state=0).reset_index(drop=True)

    def held_pairs(table, scheme):
        pairs = list(zip(table["noncodingRNA"], table["gene"]))
        return sorted(sorted(pairs[i] for i in held) for _fit, held in grouped_cv.make_splits(scheme, table))

    for scheme in grouped_cv.GROUPED_SCHEMES:
        assert held_pairs(grouped_table, scheme) == held_pairs(shuffled, scheme)


def test_the_normal_scheme_is_the_stratified_folds_of_every_model(grouped_table):
    features = run_trees.feature_table(grouped_table, "A")
    expected = [held.tolist() for _fit, held in run_trees.make_folds().split(features, grouped_table["label"])]
    assert [held.tolist() for _f, held in grouped_cv.make_splits("normal", grouped_table)] == expected


def test_site_schemes_use_stratified_group_kfold_with_seed_42_and_mirna_uses_group_kfold(grouped_table):
    labels = grouped_table["label"].to_numpy()
    placeholder = np.zeros(len(grouped_table))
    for scheme in ("site", "site_exact"):
        ids = grouped_cv.group_ids(scheme, grouped_table).to_numpy()
        expected = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42).split(placeholder, labels, ids)
        assert [h.tolist() for _f, h in grouped_cv.make_splits(scheme, grouped_table)] == [h.tolist() for _f, h in expected]
    ids = grouped_cv.group_ids("mirna", grouped_table).to_numpy()
    expected = GroupKFold(n_splits=5).split(placeholder, labels, ids)
    assert [h.tolist() for _f, h in grouped_cv.make_splits("mirna", grouped_table)] == [h.tolist() for _f, h in expected]


def test_unknown_scheme_is_an_error(grouped_table):
    with pytest.raises(ValueError):
        grouped_cv.make_splits("family", grouped_table)


# ---------- running the models ----------

@pytest.fixture
def few_trees(monkeypatch):
    monkeypatch.setattr(run_trees, "N_TREES", 20)


def test_columns_of_the_groups():
    assert grouped_cv.columns_of("A") == run_trees.FEATURE_GROUPS["A"]
    assert grouped_cv.columns_of("AB") == run_trees.FEATURE_GROUPS["A"] + run_trees.FEATURE_GROUPS["B"]


def test_run_writes_the_five_tables(grouped_table, tmp_path, few_trees):
    tables = grouped_cv.run(grouped_table, tmp_path)
    out_dir = tmp_path / "grouped_cv"
    assert set(tables) == {"cv_scores", "summary", "paired_differences", "groups", "overlap"}
    for name in tables:
        assert (out_dir / f"{name}.csv").exists()
        pd.testing.assert_frame_equal(pd.read_csv(out_dir / f"{name}.csv"), tables[name], check_dtype=False)

    scores = tables["cv_scores"]
    assert list(scores.columns) == grouped_cv.SCORE_COLUMNS
    assert set(scores["model"]) == {"rule_A_canonical", "logreg_AB", "rf_AB", "rf_ABC"}
    assert set(scores["scheme"]) == set(grouped_cv.SCHEMES)
    assert len(scores) == 4 * 4 * 5
    # every model and scheme: 5 folds, and the held-out parts together are all the 98 rows
    for _key, part in scores.groupby(["model", "scheme"]):
        assert part["fold"].tolist() == [1, 2, 3, 4, 5] and part["n_held"].sum() == 98
    assert scores[["roc_auc", "pr_auc"]].notna().all().all()

    summary = tables["summary"]
    assert list(summary.columns) == grouped_cv.SUMMARY_COLUMNS and len(summary) == 16
    row = summary[(summary["model"] == "logreg_AB") & (summary["scheme"] == "mirna")].iloc[0]
    part = scores[(scores["model"] == "logreg_AB") & (scores["scheme"] == "mirna")]
    assert row["roc_auc_mean"] == pytest.approx(part["roc_auc"].mean())
    assert row["roc_auc_sd"] == pytest.approx(part["roc_auc"].std(ddof=1))
    assert (row["held_min"], row["held_max"]) == (part["n_held"].min(), part["n_held"].max())

    assert list(tables["groups"]["scheme"]) == grouped_cv.GROUPED_SCHEMES
    assert tables["groups"].set_index("scheme").loc["site", "groups"] == 47


def test_run_normal_scheme_gives_what_run_trees_gives(grouped_table, tmp_path, few_trees):
    tables = grouped_cv.run(grouped_table, tmp_path, model_names=["logreg_ab", "rf_abc"], schemes=["normal"])
    for name in ("logreg_ab", "rf_abc"):
        folder, model_class, groups = run_trees.MODELS[name]
        direct = run_trees.cross_validate(model_class, run_trees.feature_table(grouped_table, groups),
                                          grouped_table["label"])
        mine = tables["cv_scores"][tables["cv_scores"]["model"] == folder].reset_index(drop=True)
        assert mine["roc_auc"].tolist() == direct["roc_auc"].tolist()
        assert mine["pr_auc"].tolist() == direct["pr_auc"].tolist()


def test_paired_table_by_hand():
    rows = []
    for model, values in {"rf_AB": [0.60, 0.70, 0.80], "rf_ABC": [0.70, 0.90, 0.80]}.items():
        for fold, value in enumerate(values, start=1):
            rows.append({"model": model, "scheme": "site", "fold": fold, "n_held": 10, "roc_auc": value, "pr_auc": value})
    paired = grouped_cv.paired_table(pd.DataFrame(rows), pairs=[("rf_ABC", "rf_AB"), ("rf_AB", "logreg_AB")])
    # differences 0.1, 0.2, 0.0: mean 0.1, deviations 0, 0.1, -0.1 -> sd = sqrt(0.02 / 2) = 0.1, better in 2 of 3 folds.
    # The second pair is left out because logreg_AB is not in the table.
    assert len(paired) == 2 and set(paired["metric"]) == {"roc_auc", "pr_auc"}
    row = paired.iloc[0]
    assert (row["first"], row["second"], row["scheme"]) == ("rf_ABC", "rf_AB", "site")
    assert row["mean_difference"] == pytest.approx(0.1) and row["sd_difference"] == pytest.approx(0.1)
    assert (row["folds_first_better"], row["folds"]) == (2, 3)


def test_compare_with_saved(tmp_path):
    scores = pd.DataFrame({"model": ["logreg_AB"] * 4, "scheme": ["normal"] * 2 + ["site"] * 2,
                           "fold": [1, 2, 1, 2], "n_held": [5] * 4,
                           "roc_auc": [0.7, 0.8, 0.5, 0.6], "pr_auc": [0.75, 0.85, 0.55, 0.65]})
    assert "does not exist" in grouped_cv.compare_with_saved(scores, tmp_path)[0]
    folder = tmp_path / "logreg_AB"
    folder.mkdir()
    pd.DataFrame({"fold": [1, 2], "roc_auc": [0.7, 0.8], "pr_auc": [0.75, 0.85]}).to_csv(folder / "cv_scores.csv", index=False)
    assert grouped_cv.compare_with_saved(scores, tmp_path) == []          # the `site` rows are not compared
    pd.DataFrame({"fold": [1, 2], "roc_auc": [0.7, 0.81], "pr_auc": [0.75, 0.85]}).to_csv(folder / "cv_scores.csv", index=False)
    assert len(grouped_cv.compare_with_saved(scores, tmp_path)) == 1
