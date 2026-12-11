"""Composition of the target site (feature group C): three simple numbers.

The site is read as it is, letters A/C/G/T only (T stands for U). The miRNA is
not used.

    site_gc            (number of G + number of C) / length of the site
    site_a             (number of A) / length of the site
    site_longest_run   length of the longest stretch of the same letter

The fraction of A/U is exactly 1 - site_gc, so it is not a separate feature.
"""
from itertools import groupby

from src import features

COMPOSITION_FEATURES = ["site_gc", "site_a", "site_longest_run"]


def site_composition(site):
    """{"site_gc": fraction, "site_a": fraction, "site_longest_run": whole number}."""
    features.check_letters(site, "site")
    if not site:
        raise ValueError("site is empty")
    length = len(site)
    return {
        "site_gc": (site.count("G") + site.count("C")) / length,
        "site_a": site.count("A") / length,
        "site_longest_run": max(sum(1 for _ in run) for _, run in groupby(site)),
    }
