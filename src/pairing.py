"""Pairing of a miRNA with a target site: non-canonical seeds and the best ungapped alignment.

Letters are A/C/G/T only, T stands for U (like in the data). A miRNA is written
5'->3', nt 1 is its first letter and the seed is nt 2-8. The site is read 5'->3'.

Pair score of two letters facing each other (miRNA letter, site letter):
    G-C = 3, A-U = 2, G-U (the wobble, in both directions) = 1, anything else
    (a mismatch) = 0. G-C and A-U are the "Watson-Crick" pairs.

miRNA and site pair antiparallel. A miRNA of L nt placed at `start` faces the
site backwards: nt k (k = 1..L) faces site[start + L - k]. So site[start] faces
the last nt (the 3' end) and site[start + L - 1] faces nt 1. A perfect site is
the reverse complement of the miRNA.

Non-canonical seeds. The seed window is 7 site letters that face nt 8, 7, ...,
2 (in this order). The canonical window is revcomp(nt 2-8). Flags, 1 if some
window of the site has it:
    seed_1mm   exactly one mismatch, the other six pairs Watson-Crick
    seed_gu    exactly one G-U wobble, the other six pairs Watson-Crick
A perfect window sets neither flag (it is canonical, see src/features.py), and
neither does a window with two or more deviations. A deviation at nt 2 or nt 8
counts too, so then a canonical 6mer or offset 6mer is also present: the flags
are not exclusive.

Best alignment. Ungapped, the whole miRNA slides over the site. The miRNA may
stick out of the site at either end: a nt that faces no site letter scores 0.
Only the seed (nt 2-8) has to lie inside the site, so `start` goes from
8 - L to len(site) + 1 - L (-14 ... 29 for 22 nt and a 50-nt site). The
placement with the highest total score is kept, a tie goes to the smallest
start. At that placement seed_score is the score of nt 2-8 and supp_score the
score of nt 13-16 (3' supplementary pairing). A nt that the miRNA does not have
(nt 16 of a 15-nt miRNA) scores 0.
"""
from src import features

NONCANONICAL_TYPES = ["seed_1mm", "seed_gu"]

_SEED_FIRST_NT, _SEED_LAST_NT = 2, 8
_SEED_SIZE = _SEED_LAST_NT - _SEED_FIRST_NT + 1      # 7
_SUPP_FIRST_NT, _SUPP_LAST_NT = 13, 16

_PAIR_SCORES = {
    ("G", "C"): 3, ("C", "G"): 3,
    ("A", "T"): 2, ("T", "A"): 2,
    ("G", "T"): 1, ("T", "G"): 1,
}


def _score(mirna_letter, site_letter):
    """Pair score of two letters that are already known to be A/C/G/T."""
    return _PAIR_SCORES.get((mirna_letter, site_letter), 0)


def _check_input(mirna, site):
    """Raise ValueError for bad letters, a miRNA without nt 8 or a site shorter than the seed window."""
    features.check_letters(mirna, "miRNA")
    features.check_letters(site, "site")
    if len(mirna) < _SEED_LAST_NT:
        raise ValueError(f"miRNA has {len(mirna)} nt, but the seed (nt 2-8) needs at least {_SEED_LAST_NT}")
    if len(site) < _SEED_SIZE:
        raise ValueError(f"site has {len(site)} letters, but the seed window needs at least {_SEED_SIZE}")


def pair_score(mirna_letter, site_letter):
    """Score of one pair: G-C 3, A-U 2, G-U 1, any other combination 0."""
    for letter, what in ((mirna_letter, "miRNA letter"), (site_letter, "site letter")):
        if len(letter) != 1:
            raise ValueError(f"{what} must be exactly one letter, got {letter!r}")
        features.check_letters(letter, what)
    return _score(mirna_letter, site_letter)


def noncanonical_seed_flags(mirna, site):
    """{"seed_1mm": 0 or 1, "seed_gu": 0 or 1}: a seed window with exactly one mismatch / one G-U wobble."""
    _check_input(mirna, site)
    # miRNA letters that face window index 0..6, that is nt 8, 7, ..., 2
    facing = mirna[_SEED_FIRST_NT - 1:_SEED_LAST_NT][::-1]
    one_mismatch = one_wobble = 0
    for first in range(len(site) - _SEED_SIZE + 1):
        scores = [_score(m, s) for m, s in zip(facing, site[first:first + _SEED_SIZE])]
        mismatches, wobbles = scores.count(0), scores.count(1)
        # the pairs that are neither are Watson-Crick (score 2 or 3)
        if mismatches == 1 and wobbles == 0:
            one_mismatch = 1
        if wobbles == 1 and mismatches == 0:
            one_wobble = 1
    return {"seed_1mm": one_mismatch, "seed_gu": one_wobble}


def _allowed_starts(mirna, site):
    """The `start` values for which nt 2-8 face letters inside the site."""
    return range(_SEED_LAST_NT - len(mirna), len(site) + _SEED_FIRST_NT - len(mirna))


def _nt_range_score(mirna, site, start, first_nt, last_nt):
    """Pair score of nt first_nt..last_nt at `start`. A nt that faces no site letter, or that the miRNA lacks, counts 0."""
    length = len(mirna)
    total = 0
    for nt in range(first_nt, min(last_nt, length) + 1):
        index = start + length - nt
        if 0 <= index < len(site):
            total += _score(mirna[nt - 1], site[index])
    return total


def alignment_score(mirna, site, start):
    """Total pair score of nt 1..L when the miRNA is placed at `start`."""
    _check_input(mirna, site)
    allowed = _allowed_starts(mirna, site)
    if start not in allowed:
        raise ValueError(f"start {start} is not allowed: nt 2-8 must lie inside the site, "
                         f"so start goes from {allowed[0]} to {allowed[-1]}")
    return _nt_range_score(mirna, site, start, 1, len(mirna))


def best_alignment(mirna, site):
    """The placement with the highest total score (a tie goes to the smallest start).

    Returns {"score": total, "start": start, "seed_score": score of nt 2-8,
    "supp_score": score of nt 13-16} at that placement.
    """
    _check_input(mirna, site)
    best_start, best_score = None, -1
    for start in _allowed_starts(mirna, site):
        score = _nt_range_score(mirna, site, start, 1, len(mirna))
        if score > best_score:      # strictly greater, so the leftmost start wins a tie
            best_start, best_score = start, score
    return {
        "score": best_score,
        "start": best_start,
        "seed_score": _nt_range_score(mirna, site, best_start, _SEED_FIRST_NT, _SEED_LAST_NT),
        "supp_score": _nt_range_score(mirna, site, best_start, _SUPP_FIRST_NT, _SUPP_LAST_NT),
    }
