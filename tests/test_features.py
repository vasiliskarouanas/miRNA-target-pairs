"""Tests for src/features.py: reverse complement and seed match types.

Every example is made by hand, so the expected answers do not come from the
code under test. Conventions used here:

* A miRNA is written 5'->3' with T instead of U (like in the data).
  nt 1 is its first letter (the 5' end). The seed is nt 2-8.
* miRNA and site pair antiparallel, so the site contains the REVERSE
  COMPLEMENT of the part of the miRNA that binds.
* What must appear in the site (site letters, read 5'->3'):
      8mer         revcomp(nt 2-8) + "A"
      7mer_m8      revcomp(nt 2-8)
      7mer_a1      revcomp(nt 2-7) + "A"
      6mer         revcomp(nt 2-7)
      offset_6mer  revcomp(nt 3-8)
  The "A" is the site letter that faces nt 1.
* The flags are not exclusive: an 8mer site also contains a 7mer-m8, a
  7mer-A1, a 6mer and an offset 6mer. strongest_seed_match() returns the
  strongest type (the order of SEED_TYPES) and the 0-based start of its
  leftmost occurrence in the site, or ("none", -1) if there is no match.

let-7a-5p     TGAGGTAGTAGGTTGTATAGTT
    nt 2-8 = GAGGTAG -> revcomp CTACCTC     nt 2-7 = GAGGTA -> TACCTC
    nt 3-8 = AGGTAG  -> revcomp CTACCT
miR-92a-3p    TATTGCACTTGTCCCGGCCTGT
    nt 2-8 = ATTGCAC -> revcomp GTGCAAT     nt 2-7 = ATTGCA -> TGCAAT
    nt 3-8 = TTGCAC  -> revcomp GTGCAA
"""
import pytest

from src import features

LET7A = "TGAGGTAGTAGGTTGTATAGTT"
MIR92A = "TATTGCACTTGTCCCGGCCTGT"

# strongest first
ALL_FIVE = ["8mer", "7mer_m8", "7mer_a1", "6mer", "offset_6mer"]
WEAKER_THAN_8MER = ["7mer_m8", "6mer", "offset_6mer"]  # what a 7mer-m8 site contains


def site_with(core, left=10, filler="G"):
    """A 50-nt site: filler letters, then `core` starting at index `left`, then filler.

    The filler letter is chosen so that it can never be part of a match: for
    let-7a the patterns contain only C, T and A; for miR-92a no pattern starts with C.
    """
    right = 50 - left - len(core)
    assert right >= 0
    return filler * left + core + filler * right


def expected_flags(*found):
    """The flags we expect: 1 for the given types, 0 for the other ones."""
    return {name: int(name in found) for name in ALL_FIVE}


# ---------- reverse complement ----------

REVCOMP_CASES = [
    ("A", "T"), ("C", "G"), ("G", "C"), ("T", "A"),
    ("AACG", "CGTT"),          # not only the complement (TTGC), not only the reverse (GCAA)
    ("GAATTC", "GAATTC"),      # a palindrome is its own reverse complement
    ("GAGGTAG", "CTACCTC"),    # the let-7a seed
    (LET7A, "AACTATACAACCTACTACCTCA"),
]


@pytest.mark.parametrize("seq, expected", REVCOMP_CASES)
def test_revcomp(seq, expected):
    assert features.revcomp(seq) == expected


def test_revcomp_twice_gives_the_original():
    assert features.revcomp(features.revcomp(MIR92A)) == MIR92A


@pytest.mark.parametrize("bad", ["ACGN", "ACGU", "acgt", "AC GT"])
def test_revcomp_rejects_other_letters(bad):
    with pytest.raises(ValueError):
        features.revcomp(bad)


# ---------- seed match types ----------

def test_seed_types_are_listed_from_strongest_to_weakest():
    assert features.SEED_TYPES == ALL_FIVE


# (miRNA, site, types that must be found, strongest = (type, 0-based start))
EXAMPLES = [
    # one example of each canonical type, let-7a, core placed at index 10
    pytest.param(LET7A, site_with("CTACCTCA"), ALL_FIVE, ("8mer", 10), id="let7a-8mer"),
    pytest.param(LET7A, site_with("CTACCTCG"), WEAKER_THAN_8MER, ("7mer_m8", 10),
                 id="let7a-7mer-m8: the letter after is not A"),
    pytest.param(LET7A, site_with("ATACCTCA"), ["7mer_a1", "6mer"], ("7mer_a1", 11),
                 id="let7a-7mer-a1: the letter before is not C"),
    pytest.param(LET7A, site_with("TACCTCG"), ["6mer"], ("6mer", 10), id="let7a-6mer"),
    pytest.param(LET7A, site_with("CTACCTG"), ["offset_6mer"], ("offset_6mer", 10),
                 id="let7a-offset-6mer"),
    # no match
    pytest.param(LET7A, site_with("CTACCGCA"), [], ("none", -1),
                 id="let7a-one-mismatch-in-the-seed-is-not-canonical"),
    pytest.param(LET7A, site_with(""), [], ("none", -1), id="let7a-site-without-any-match"),
    # another miRNA, so nothing is hard-coded for let-7a (filler C, see site_with)
    pytest.param(MIR92A, site_with("GTGCAATA", filler="C"), ALL_FIVE, ("8mer", 10),
                 id="mir92a-8mer"),
    pytest.param(MIR92A, site_with("GTGCAATC", filler="C"), WEAKER_THAN_8MER, ("7mer_m8", 10),
                 id="mir92a-7mer-m8"),
    pytest.param(MIR92A, site_with("", filler="C"), [], ("none", -1),
                 id="mir92a-site-without-any-match"),
    # edges of the 50-nt site
    pytest.param(LET7A, "CTACCTCA" + "G" * 42, ALL_FIVE, ("8mer", 0), id="8mer-at-the-start"),
    pytest.param(LET7A, "G" * 42 + "CTACCTCA", ALL_FIVE, ("8mer", 42), id="8mer-at-the-end"),
    pytest.param(LET7A, "G" * 43 + "CTACCTC", WEAKER_THAN_8MER, ("7mer_m8", 43),
                 id="7mer-m8-at-the-very-end: no letter after, so no 8mer"),
    # several matches in one site
    pytest.param(LET7A, "G" * 5 + "TACCTCG" + "G" * 18 + "CTACCTCA" + "G" * 12,
                 ALL_FIVE, ("8mer", 30), id="the-strongest-wins-over-the-leftmost"),
    pytest.param(LET7A, "G" * 3 + "CTACCTCA" + "G" * 10 + "CTACCTCA" + "G" * 21,
                 ALL_FIVE, ("8mer", 3), id="same-type-twice: the leftmost"),
    pytest.param(LET7A, "G" * 3 + "ATACCTCA" + "G" * 19 + "CTACCTCG" + "G" * 12,
                 ["7mer_m8", "7mer_a1", "6mer", "offset_6mer"], ("7mer_m8", 30),
                 id="7mer-m8-beats-7mer-a1-even-when-it-is-on-the-right"),
]


@pytest.mark.parametrize("mirna, site, found, strongest", EXAMPLES)
def test_seed_match_flags(mirna, site, found, strongest):
    assert len(site) == 50
    assert features.seed_match_flags(mirna, site) == expected_flags(*found)


@pytest.mark.parametrize("mirna, site, found, strongest", EXAMPLES)
def test_strongest_seed_match(mirna, site, found, strongest):
    assert features.strongest_seed_match(mirna, site) == strongest


# The three most likely orientation bugs: the site holds the complement but not
# reversed, only the reverse, or the seed exactly as written. None is a match.
ORIENTATION_CASES = [
    pytest.param("CTCCATCA", id="complement-only"),
    pytest.param("GATGGAGA", id="reverse-only"),
    pytest.param("GAGGTAGA", id="seed-as-written"),
]


@pytest.mark.parametrize("core", ORIENTATION_CASES)
def test_wrong_orientation_is_not_a_match(core):
    site = site_with(core)
    assert features.seed_match_flags(LET7A, site) == expected_flags()
    assert features.strongest_seed_match(LET7A, site) == ("none", -1)


# Only nt 2-8 matter. The site is always the let-7a 8mer (starts at index 10).
SEED_SITE = site_with("CTACCTCA")
SEED_POSITION_CASES = [
    pytest.param("CGAGGTAGTAGGTTGTATAGTT", ALL_FIVE, ("8mer", 10),
                 id="nt1-changed: no effect"),
    pytest.param("TGAGGTAG" + "C" * 14, ALL_FIVE, ("8mer", 10),
                 id="nt9-22-changed: no effect"),
    pytest.param("TGAGGTACTAGGTTGTATAGTT", ["7mer_a1", "6mer"], ("7mer_a1", 11),
                 id="nt8-changed: only the types that do not use nt 8 remain"),
    pytest.param("TAAGGTAGTAGGTTGTATAGTT", ["offset_6mer"], ("offset_6mer", 10),
                 id="nt2-changed: only the offset 6mer (nt 3-8) remains"),
]


@pytest.mark.parametrize("mirna, found, strongest", SEED_POSITION_CASES)
def test_only_nt_2_to_8_decide_the_seed_match(mirna, found, strongest):
    assert len(mirna) == 22
    assert features.seed_match_flags(mirna, SEED_SITE) == expected_flags(*found)
    assert features.strongest_seed_match(mirna, SEED_SITE) == strongest


# ---------- bad input is an error, never fixed silently ----------

@pytest.mark.parametrize("function_name", ["seed_match_flags", "strongest_seed_match"])
@pytest.mark.parametrize("mirna, site", [
    pytest.param("TGAGGTA", site_with(""), id="miRNA shorter than 8 nt: there is no nt 8"),
    pytest.param("UGAGGUAGUAGGUUGUAUAGUU", site_with(""), id="U instead of T in the miRNA"),
    pytest.param(LET7A, "N" * 50, id="N in the site"),
])
def test_bad_input_is_an_error(function_name, mirna, site):
    with pytest.raises(ValueError):
        getattr(features, function_name)(mirna, site)
