"""Features of a miRNA / target-site pair.

So far: reverse complement and the five canonical seed match types.

A miRNA is written 5'->3' with T instead of U, like in the data. nt 1 is its
first letter and the seed is nt 2-8. miRNA and site pair antiparallel, so the
site holds the reverse complement of the part of the miRNA that binds. What
must appear in the site (read 5'->3'):

    8mer         revcomp(nt 2-8) + "A"
    7mer_m8      revcomp(nt 2-8)
    7mer_a1      revcomp(nt 2-7) + "A"
    6mer         revcomp(nt 2-7)
    offset_6mer  revcomp(nt 3-8)

The "A" is the site letter that faces nt 1. It does not depend on which letter
nt 1 is. Only exact matches are looked for here. The types are not exclusive:
an 8mer site also holds the other four.
"""

# strongest first
SEED_TYPES = ["8mer", "7mer_m8", "7mer_a1", "6mer", "offset_6mer"]

_SEED_END = 8  # the seed ends at nt 8, so a miRNA needs at least 8 nt
_COMPLEMENT = str.maketrans("ACGT", "TGCA")


def _check_letters(seq, what):
    """Raise ValueError if seq has letters other than A/C/G/T. We never fix input silently."""
    other = sorted(set(seq) - set("ACGT"))
    if other:
        raise ValueError(f"{what} has letters other than A/C/G/T: {other}")


def revcomp(seq):
    """Reverse complement of a DNA string (the miRNA is written with T, not U)."""
    _check_letters(seq, "sequence")
    return seq.translate(_COMPLEMENT)[::-1]


def _seed_starts(mirna, site):
    """Start (0-based) of the leftmost match of each seed type in the site, or -1."""
    _check_letters(mirna, "miRNA")
    _check_letters(site, "site")
    if len(mirna) < _SEED_END:
        raise ValueError(f"miRNA has {len(mirna)} nt, but the seed (nt 2-8) needs at least {_SEED_END}")
    nt_2_to_8 = revcomp(mirna[1:8])
    nt_2_to_7 = revcomp(mirna[1:7])
    patterns = {
        "8mer": nt_2_to_8 + "A",
        "7mer_m8": nt_2_to_8,
        "7mer_a1": nt_2_to_7 + "A",
        "6mer": nt_2_to_7,
        "offset_6mer": revcomp(mirna[2:8]),
    }
    return {name: site.find(patterns[name]) for name in SEED_TYPES}


def seed_match_flags(mirna, site):
    """1 if the seed type is found anywhere in the site, else 0: {type: 0 or 1}."""
    starts = _seed_starts(mirna, site)
    return {name: int(starts[name] >= 0) for name in SEED_TYPES}


def strongest_seed_match(mirna, site):
    """(type, start) of the strongest seed type found, or ("none", -1).

    The start is the 0-based index in the site of the leftmost occurrence of
    that type.
    """
    starts = _seed_starts(mirna, site)
    for name in SEED_TYPES:
        if starts[name] >= 0:
            return name, starts[name]
    return "none", -1
