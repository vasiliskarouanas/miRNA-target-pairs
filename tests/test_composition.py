"""Tests for src/composition.py (feature group C: composition of the site).

Every example is made by hand, so the expected answers do not come from the
code under test. The site is read as it is (letters A/C/G/T, T stands for U):

    site_gc            (number of G + number of C) / length of the site
    site_a             (number of A) / length of the site
    site_longest_run   length of the longest stretch of the same letter

The fraction of A/U is exactly 1 - site_gc (only A/C/G/T exist), so it is not a
separate feature. All sites here have 50 letters, like in the data.
"""
import pytest

from src import composition


def test_the_features_are_listed_in_this_order():
    assert composition.COMPOSITION_FEATURES == ["site_gc", "site_a", "site_longest_run"]


# (site, G+C count, A count, longest run)
EXAMPLES = [
    pytest.param("A" * 50, 0, 50, 50, id="only A"),
    pytest.param("G" * 50, 50, 0, 50, id="only G"),
    # A 13, C 13, G 12, T 12: G+C = 25, no letter repeats next to itself
    pytest.param("ACGT" * 12 + "AC", 25, 13, 1, id="all four letters, no repeat"),
    # ACGT x10 gives 10 of each, then A 4, G 4, C 2: A 14, C 12, G 14, T 10. Runs: AAAA, GGGG, CC
    pytest.param("ACGT" * 10 + "AAAAGGGGCC", 26, 14, 4, id="two runs of 4: the longest is 4"),
    # G 6 + 11 = 17, C 11, A 11, T 11. The longest run (6) is at the very start
    pytest.param("G" * 6 + "ACGT" * 11, 28, 11, 6, id="longest run at the start of the site"),
    # A 11 + 6 = 17, C 11, G 11, T 11. The longest run (6) is at the very end
    pytest.param("ACGT" * 11 + "A" * 6, 22, 17, 6, id="longest run at the end of the site"),
    # "ACGT" x5 ends with T and the 7 T that follow join it: a run of 8 (not 7).
    # A 5 + 5 + 1 = 11, C 11, G 11, T 5 + 7 + 5 = 17
    pytest.param("ACGT" * 5 + "T" * 7 + "ACGT" * 5 + "ACG", 22, 11, 8,
                 id="a run that continues from the letter before it"),
]


@pytest.mark.parametrize("site, gc_count, a_count, longest_run", EXAMPLES)
def test_site_composition(site, gc_count, a_count, longest_run):
    assert len(site) == 50
    result = composition.site_composition(site)
    assert list(result) == composition.COMPOSITION_FEATURES
    assert result["site_gc"] == pytest.approx(gc_count / 50)
    assert result["site_a"] == pytest.approx(a_count / 50)
    assert result["site_longest_run"] == longest_run


def test_the_run_length_is_a_whole_number():
    assert isinstance(composition.site_composition("A" * 50)["site_longest_run"], int)


@pytest.mark.parametrize("site", [
    pytest.param("N" * 50, id="N in the site"),
    pytest.param("U" * 50, id="U instead of T"),
    pytest.param("a" * 50, id="lower case"),
    pytest.param("", id="empty site"),
])
def test_bad_input_is_an_error(site):
    with pytest.raises(ValueError):
        composition.site_composition(site)
