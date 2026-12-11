"""Tests for src/pairing.py: non-canonical seeds, pair score, best alignment.

Every example is made by hand, so the expected answers do not come from the
code under test. Conventions used here:

* Letters are A/C/G/T only. T stands for U (like in the data).
* A pair is (miRNA letter, site letter) facing each other. Pair score:
      G-C = 3   miRNA G with site C, or miRNA C with site G
      A-U = 2   miRNA A with site T, or miRNA T with site A
      G-U = 1   miRNA G with site T, or miRNA T with site G (the wobble)
      anything else = 0   (a mismatch costs nothing extra, it just scores 0)
  A "Watson-Crick" pair is a G-C or an A-U pair.
* miRNA and site pair antiparallel. A miRNA of L nt placed at `start` faces the
  site backwards: nt k (k = 1..L) faces site[start + L - k]. So site[start]
  faces the LAST nt (the 3' end) and site[start + L - 1] faces nt 1. A perfect
  site is the reverse complement of the miRNA. The miRNA may stick out of the
  site at either end: a nt that faces no site letter scores 0. Only nt 2-8 (the
  seed) must lie inside the site, so for L = 22 and a 50-nt site `start` can be
  -14 ... 29. (In TRAIN, 153 of the 992 pairs with a canonical seed match, 15%,
  have the seed so far to the left that a 22-nt miRNA does not fit inside the
  site, so the miRNA has to be allowed to stick out.)
* The seed window is 7 site letters that face nt 8, 7, 6, 5, 4, 3, 2 (in this
  order, read 5'->3' in the site). The canonical window (7mer-m8) is
  revcomp(nt 2-8). Non-canonical flags (1 = some window of the site has it):
      seed_1mm   exactly one mismatch, the other six pairs Watson-Crick
      seed_gu    exactly one G-U wobble, the other six pairs Watson-Crick
  A perfect window is canonical, so it sets neither flag. Two or more
  deviations (two mismatches, two wobbles, a mismatch and a wobble) set
  neither flag. A deviation at nt 2 or nt 8 counts too; then the other six
  pairs are a canonical 6mer or offset 6mer, so the canonical flags (group A)
  are also set. The flags are not exclusive.
* best_alignment() looks at all allowed placements and keeps the one with the
  highest total score (a tie goes to the smallest start). At that placement it
  also reports seed_score = pair score of nt 2-8 and supp_score = pair score of
  nt 13-16 (the 3' supplementary pairing). A nt that faces no site letter, or
  that the miRNA does not have (nt 16 of a 15-nt miRNA), scores 0.

let-7a (22 nt)  TGAGGTAGTAGGTTGTATAGTT
    perfect site (revcomp)  AACTATACAACCTACTACCTCA
    letters: 8 G, 5 A, 9 T, no C
    seed window, index 0..6 faces nt 8..2:
        window index     0  1  2  3  4  5  6
        faces miRNA nt   8  7  6  5  4  3  2
        miRNA letter     G  A  T  G  G  A  G
        canonical site   C  T  A  C  C  T  C     = "CTACCTC"
    perfect score = 8 G x 3 + 5 A x 2 + 9 T x 2 = 52, seed (nt 2-8: G A G G T A G) = 18,
    supp (nt 13-16: T T G T) = 2 + 2 + 3 + 2 = 9
    in the perfect site the letter facing nt k is site_core[22 - k]
miR-92a (22 nt)  TATTGCACTTGTCCCGGCCTGT
    perfect site (revcomp)  ACAGGCCGGGACAAGTGCAATA
    perfect score = 12 G/C x 3 + 10 A/T x 2 = 56, seed (nt 2-8: A T T G C A C) = 17,
    supp (nt 13-16: C C C G) = 4 x 3 = 12
    seed window, index 0..6 faces nt 8..2, canonical "GTGCAAT"
"""
import pytest

from src import features, pairing

LET7A = "TGAGGTAGTAGGTTGTATAGTT"
MIR92A = "TATTGCACTTGTCCCGGCCTGT"
LET7A_SITE = "AACTATACAACCTACTACCTCA"      # perfect site of let-7a, 22 nt
MIR92A_SITE = "ACAGGCCGGGACAAGTGCAATA"     # perfect site of miR-92a, 22 nt

# strongest first (the canonical types of src/features.py)
ALL_FIVE = ["8mer", "7mer_m8", "7mer_a1", "6mer", "offset_6mer"]


def site_with(core, left=10, filler="G"):
    """A 50-nt site: filler letters, then `core` starting at index `left`, then filler."""
    right = 50 - left - len(core)
    assert right >= 0
    return filler * left + core + filler * right


def change(seq, index, letter):
    """`seq` with the letter at 0-based `index` replaced (a hand-made variant of a perfect site)."""
    assert seq[index] != letter
    return seq[:index] + letter + seq[index + 1:]


def expected_flags(*found):
    """The canonical flags we expect: 1 for the given types, 0 for the other ones."""
    return {name: int(name in found) for name in ALL_FIVE}


def test_the_perfect_sites_are_the_reverse_complements():
    assert features.revcomp(LET7A) == LET7A_SITE
    assert features.revcomp(MIR92A) == MIR92A_SITE


# ---------- pair score of one pair ----------

# (miRNA letter, site letter, score): all 16 combinations
PAIR_SCORES = [
    ("A", "A", 0), ("A", "C", 0), ("A", "G", 0), ("A", "T", 2),
    ("C", "A", 0), ("C", "C", 0), ("C", "G", 3), ("C", "T", 0),
    ("G", "A", 0), ("G", "C", 3), ("G", "G", 0), ("G", "T", 1),
    ("T", "A", 2), ("T", "C", 0), ("T", "G", 1), ("T", "T", 0),
]


def test_the_pair_table_has_all_16_combinations():
    assert len({(m, s) for m, s, _ in PAIR_SCORES}) == 16


@pytest.mark.parametrize("mirna_letter, site_letter, expected", PAIR_SCORES)
def test_pair_score(mirna_letter, site_letter, expected):
    assert pairing.pair_score(mirna_letter, site_letter) == expected


@pytest.mark.parametrize("mirna_letter, site_letter", [
    pytest.param("N", "A", id="N"),
    pytest.param("A", "U", id="U instead of T"),
    pytest.param("a", "T", id="lower case"),
    pytest.param("AC", "G", id="two letters"),
    pytest.param("", "A", id="no letter"),
])
def test_pair_score_bad_input_is_an_error(mirna_letter, site_letter):
    with pytest.raises(ValueError):
        pairing.pair_score(mirna_letter, site_letter)


# ---------- score of one placement of the miRNA ----------

SITE_PERFECT = site_with(LET7A_SITE, left=10)      # perfect pairing, start 10

# (miRNA, site, start, score)
PLACEMENT_SCORES = [
    pytest.param(LET7A, SITE_PERFECT, 10, 52, id="perfect: 8 G x3 + 5 A x2 + 9 T x2"),
    pytest.param(LET7A, site_with(LET7A_SITE, left=28), 28, 52, id="perfect, at the very end of the site"),
    pytest.param(LET7A, site_with(LET7A_SITE, left=0), 0, 52, id="perfect, at the very start of the site"),
    pytest.param(LET7A, site_with(change(LET7A_SITE, 7, "A")), 10, 49,
                 id="mismatch at nt 15 (G faces A): 52 - 3"),
    pytest.param(LET7A, site_with(change(LET7A_SITE, 7, "T")), 10, 50,
                 id="wobble at nt 15 (miRNA G, site U): 52 - 3 + 1"),
    pytest.param(LET7A, site_with(change(LET7A_SITE, 0, "G")), 10, 51,
                 id="wobble at nt 22 (miRNA U, site G): 52 - 2 + 1"),
    pytest.param(LET7A, SITE_PERFECT, 11, 15,
                 id="one letter to the right of the perfect placement: only 15"),
    # the miRNA sticks out of the site: what faces no site letter scores 0
    pytest.param(LET7A, LET7A_SITE[6:] + "G" * 34, -6, 39,
                 id="3' end sticks out: nt 22-17 (T T G A T A = 13) face nothing, 52 - 13"),
    pytest.param(LET7A, "G" * 29 + LET7A_SITE[:21], 29, 50,
                 id="nt 1 sticks out at the right end: it would score 2 (T-A), 52 - 2"),
    pytest.param(LET7A, "G" * 50, -14, 2,
                 id="furthest left: only nt 8-1 face the site, G only gives 1 to nt 6 and nt 1 (U)"),
    pytest.param(LET7A, "G" * 50, 29, 8,
                 id="furthest right, all-G: 9 T minus nt 1 that sticks out"),
    # a site of one letter: the score only depends on the miRNA letters (8 G, 5 A, 9 T)
    pytest.param(LET7A, "A" * 50, 0, 18, id="all-A site: 9 T x 2"),
    pytest.param(LET7A, "C" * 50, 28, 24, id="all-C site: 8 G x 3"),
    pytest.param(LET7A, "G" * 50, 0, 9, id="all-G site: 9 T x 1 (wobble)"),
    pytest.param(LET7A, "T" * 50, 28, 18, id="all-T site: 5 A x 2 + 8 G x 1"),
    pytest.param(MIR92A, site_with(MIR92A_SITE, left=5, filler="C"), 5, 56,
                 id="mir92a perfect: 12 G/C x 3 + 10 A/T x 2"),
]


@pytest.mark.parametrize("mirna, site, start, expected", PLACEMENT_SCORES)
def test_alignment_score(mirna, site, start, expected):
    assert len(site) == 50
    assert pairing.alignment_score(mirna, site, start) == expected


@pytest.mark.parametrize("start", [
    pytest.param(-15, id="nt 8 would face index -1: the seed is not inside the site"),
    pytest.param(30, id="nt 2 would face index 50: the seed is not inside the site"),
])
def test_alignment_score_the_seed_must_be_inside_the_site(start):
    with pytest.raises(ValueError):
        pairing.alignment_score(LET7A, SITE_PERFECT, start)


# ---------- best placement ----------

# (miRNA, site, score, start, seed_score, supp_score). start can be -14 ... 29 for a 22-nt
# miRNA and a 50-nt site (-7 ... 36 for a 15-nt miRNA). Ties go to the leftmost start.
BEST_ALIGNMENT = [
    pytest.param(LET7A, SITE_PERFECT, 52, 10, 18, 9, id="perfect: supp = T T G T = 2 + 2 + 3 + 2"),
    pytest.param(LET7A, site_with(LET7A_SITE, left=0), 52, 0, 18, 9, id="perfect at the very start"),
    pytest.param(LET7A, site_with(LET7A_SITE, left=28), 52, 28, 18, 9, id="perfect at the very end"),
    pytest.param(LET7A, site_with(change(LET7A_SITE, 7, "A")), 49, 10, 18, 6,
                 id="mismatch at nt 15 (outside the seed, inside supp): seed stays 18, supp 9 - 3"),
    pytest.param(LET7A, site_with(change(LET7A_SITE, 7, "T")), 50, 10, 18, 7,
                 id="wobble at nt 15 (outside the seed, inside supp): supp 9 - 3 + 1"),
    pytest.param(LET7A, site_with(change(LET7A_SITE, 17, "A")), 49, 10, 15, 9,
                 id="mismatch inside the seed (nt 5): seed 18 - 3, supp stays 9"),
    pytest.param(LET7A, site_with(change(LET7A_SITE, 17, "T")), 50, 10, 16, 9,
                 id="wobble inside the seed (nt 5, miRNA G, site U): seed 18 - 3 + 1"),
    pytest.param(LET7A, site_with(change(LET7A_SITE, 16, "G")), 51, 10, 17, 9,
                 id="wobble inside the seed (nt 6, miRNA U, site G): seed 18 - 2 + 1"),
    pytest.param(LET7A, LET7A_SITE + "GGG" + LET7A_SITE + "GGG", 52, 0, 18, 9,
                 id="two perfect copies: the leftmost start"),
    pytest.param(LET7A, change(LET7A_SITE, 7, "A") + "GGG" + LET7A_SITE + "GGG", 52, 25, 18, 9,
                 id="the better copy wins even when it is on the right"),
    # only the seed pairs: the 7 letters "CTACCTC" (nt 2-8) at index 20, G everywhere else.
    # nt 8 faces index 20, so start = 20 - 14 = 6. The seed gives 18; the 15 other letters
    # face G: only the 8 T of the miRNA (nt 1, 9, 13, 14, 16, 18, 21, 22) score 1 (wobble),
    # so 18 + 8 = 26. Of nt 13-16 (T T G T) three are T, so supp = 3.
    pytest.param(LET7A, site_with("CTACCTC", left=20), 26, 6, 18, 3, id="only the seed pairs"),
    # the site has only the right part of the perfect site (its first 6 letters are missing),
    # so the 3' end of the miRNA sticks out: start -6, score 52 - 13 = 39, nt 13-16 are inside
    pytest.param(LET7A, LET7A_SITE[6:] + "G" * 34, 39, -6, 18, 9,
                 id="the 3' end of the miRNA sticks out of the site (negative start)"),
    # the site has the perfect site without its last letter: nt 1 sticks out, start 29, 52 - 2
    pytest.param(LET7A, "G" * 29 + LET7A_SITE[:21], 50, 29, 18, 9,
                 id="nt 1 sticks out at the right end of the site"),
    pytest.param(LET7A, "G" * 50, 9, 0, 1, 3,
                 id="all-G site: nothing pairs, starts 0-28 give 9 (the ones that stick out give less), the leftmost"),
    pytest.param(MIR92A, site_with(MIR92A_SITE, left=5, filler="C"), 56, 5, 17, 12,
                 id="mir92a perfect: supp = C C C G = 4 x 3"),
    # --- supp_score ---
    # mismatch at nt 14 (T faces the site letter at core index 22 - 14 = 8, A -> C): 52 - 2,
    # supp = T T G T with the second T unpaired = 2 + 0 + 3 + 2 = 7
    pytest.param(LET7A, site_with(change(LET7A_SITE, 8, "C")), 50, 10, 18, 7,
                 id="mismatch at nt 14: supp 9 - 2"),
    # the first 7 letters of the perfect site are missing: start -7, nt 22-16 stick out.
    # nt 16 is in supp but faces nothing (0): supp = 2 + 2 + 3 = 7. Score 52 - 15 = 37.
    pytest.param(LET7A, LET7A_SITE[7:] + "G" * 35, 37, -7, 18, 7,
                 id="nt 16 sticks out of the site: it counts 0, supp 9 - 2"),
    # only the 8 letters facing nt 8-1 are in the site (start -14, the furthest left):
    # nt 9-22 stick out, so supp = 0. Score = 20 (nt 1-8), seed 18.
    pytest.param(LET7A, LET7A_SITE[14:] + "G" * 42, 20, -14, 18, 0,
                 id="all of nt 13-16 stick out of the site: supp 0"),
    # a 15-nt miRNA (the first 15 nt of let-7a) has no nt 16: supp = nt 13-15 = 2 + 2 + 3 = 7.
    # Its perfect site is LET7A_SITE[7:] (15 letters): score 52 - 15 = 37.
    pytest.param(LET7A[:15], site_with(LET7A_SITE[7:]), 37, 10, 18, 7,
                 id="miRNA of 15 nt has no nt 16: it counts 0"),
]


@pytest.mark.parametrize("mirna, site, score, start, seed_score, supp_score", BEST_ALIGNMENT)
def test_best_alignment(mirna, site, score, start, seed_score, supp_score):
    assert len(site) == 50
    assert pairing.best_alignment(mirna, site) == {
        "score": score, "start": start, "seed_score": seed_score, "supp_score": supp_score}


@pytest.mark.parametrize("mirna, site, score, start, seed_score, supp_score", BEST_ALIGNMENT)
def test_best_alignment_agrees_with_the_score_of_its_placement(mirna, site, score, start, seed_score, supp_score):
    best = pairing.best_alignment(mirna, site)
    assert pairing.alignment_score(mirna, site, best["start"]) == best["score"]


@pytest.mark.parametrize("mirna, site", [
    pytest.param("TGAGGTA", "G" * 50, id="miRNA shorter than 8 nt: there is no nt 8"),
    pytest.param("UGAGGUAGUAGGUUGUAUAGUU", "G" * 50, id="U instead of T in the miRNA"),
    pytest.param(LET7A, "N" * 50, id="N in the site"),
    pytest.param(LET7A, "G" * 6, id="site shorter than the 7 letters of the seed window"),
])
def test_best_alignment_bad_input_is_an_error(mirna, site):
    with pytest.raises(ValueError):
        pairing.best_alignment(mirna, site)


# ---------- non-canonical seeds ----------

def test_noncanonical_types_are_listed_in_this_order():
    assert pairing.NONCANONICAL_TYPES == ["seed_1mm", "seed_gu"]


# (miRNA, site, seed_1mm, seed_gu, canonical types also found)
NONCANONICAL = [
    pytest.param(LET7A, site_with("CTACCTC"), 0, 0, ["7mer_m8", "6mer", "offset_6mer"],
                 id="perfect window: canonical, so neither flag"),
    # one mismatch
    pytest.param(LET7A, site_with("CTAACTC"), 1, 0, [], id="mismatch at nt 5 (G faces A)"),
    pytest.param(LET7A, site_with("CTACCTA"), 1, 0, ["offset_6mer"],
                 id="mismatch at nt 2: the other six are an offset 6mer"),
    pytest.param(LET7A, site_with("ATACCTC"), 1, 0, ["6mer"],
                 id="mismatch at nt 8: the other six are a 6mer"),
    # one G-U wobble
    pytest.param(LET7A, site_with("CTATCTC"), 0, 1, [], id="wobble at nt 5 (miRNA G, site U)"),
    pytest.param(LET7A, site_with("CTGCCTC"), 0, 1, [], id="wobble at nt 6 (miRNA U, site G)"),
    pytest.param(LET7A, site_with("CTACCTT"), 0, 1, ["offset_6mer"],
                 id="wobble at nt 2: the other six are an offset 6mer"),
    # pairs that look like a wobble but are not
    pytest.param(LET7A, site_with("CTAGCTC"), 1, 0, [], id="miRNA G facing site G is a mismatch, not a wobble"),
    pytest.param(LET7A, site_with("CTTCCTC"), 1, 0, [], id="miRNA U facing site U is a mismatch, not a wobble"),
    # too many deviations: neither flag
    pytest.param(LET7A, site_with("CTAAATC"), 0, 0, [], id="two mismatches"),
    pytest.param(LET7A, site_with("CTATTTC"), 0, 0, [], id="two wobbles"),
    pytest.param(LET7A, site_with("CTATATC"), 0, 0, [], id="one wobble and one mismatch"),
    # several windows in one site
    pytest.param(LET7A, "G" * 5 + "CTAACTC" + "G" * 3 + "CTATCTC" + "G" * 28, 1, 1, [],
                 id="a mismatch window and a wobble window in the same site"),
    pytest.param(LET7A, "G" * 3 + "CTACCTCA" + "G" * 7 + "CTAACTC" + "G" * 25, 1, 0, ALL_FIVE,
                 id="an 8mer and, somewhere else, a mismatch window: the flags are independent"),
    # the window can be at the very edges of the site
    pytest.param(LET7A, "CTAACTC" + "G" * 43, 1, 0, [], id="mismatch window at the very start of the site"),
    pytest.param(LET7A, "G" * 43 + "CTATCTC", 0, 1, [], id="wobble window at the very end of the site"),
    # only nt 2-8 decide: nt 1 and nt 9-22 are changed to C
    pytest.param("C" + LET7A[1:8] + "C" * 14, site_with("CTAACTC"), 1, 0, [],
                 id="nt 1 and nt 9-22 changed: mismatch flag is the same"),
    pytest.param("C" + LET7A[1:8] + "C" * 14, site_with("CTATCTC"), 0, 1, [],
                 id="nt 1 and nt 9-22 changed: wobble flag is the same"),
    # another miRNA, so nothing is hard-coded for let-7a (filler C)
    pytest.param(MIR92A, site_with("GTGCAAT", filler="C"), 0, 0, ["7mer_m8", "6mer", "offset_6mer"],
                 id="mir92a perfect window: neither flag"),
    pytest.param(MIR92A, site_with("GTGCCAT", filler="C"), 1, 0, [], id="mir92a mismatch at nt 4 (U faces C)"),
    pytest.param(MIR92A, site_with("GTGTAAT", filler="C"), 0, 1, [], id="mir92a wobble at nt 5 (miRNA G, site U)"),
    pytest.param(MIR92A, site_with("GTGCGAT", filler="C"), 0, 1, [], id="mir92a wobble at nt 4 (miRNA U, site G)"),
]


@pytest.mark.parametrize("mirna, site, seed_1mm, seed_gu, canonical", NONCANONICAL)
def test_noncanonical_seed_flags(mirna, site, seed_1mm, seed_gu, canonical):
    assert len(site) == 50
    assert pairing.noncanonical_seed_flags(mirna, site) == {"seed_1mm": seed_1mm, "seed_gu": seed_gu}


# The canonical flags of group A answer the same examples (so the overlap with the
# non-canonical flags is written down, and the new code cannot change group A).
@pytest.mark.parametrize("mirna, site, seed_1mm, seed_gu, canonical", NONCANONICAL)
def test_canonical_flags_of_the_same_examples(mirna, site, seed_1mm, seed_gu, canonical):
    assert features.seed_match_flags(mirna, site) == expected_flags(*canonical)


@pytest.mark.parametrize("mirna, site", [
    pytest.param("TGAGGTA", site_with(""), id="miRNA shorter than 8 nt: there is no nt 8"),
    pytest.param("UGAGGUAGUAGGUUGUAUAGUU", site_with(""), id="U instead of T in the miRNA"),
    pytest.param(LET7A, "N" * 50, id="N in the site"),
    pytest.param(LET7A, "G" * 6, id="site shorter than the 7 letters of the seed window"),
])
def test_noncanonical_seed_flags_bad_input_is_an_error(mirna, site):
    with pytest.raises(ValueError):
        pairing.noncanonical_seed_flags(mirna, site)
