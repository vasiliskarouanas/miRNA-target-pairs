"""Shared hand-made tables for the tests of the grouped CV (tests/test_grouped_cv.py, test_group_b_parts.py).

Everything is built from fixed seeds and fixed text: no data file, no network.
"""
import random

import pandas as pd
import pytest

LET7A = "TGAGGTAGTAGGTTGTATAGTT"
MIR92A = "TATTGCACTTGTCCCGGCCTGT"
MIRNAS = [LET7A, MIR92A, "TAGCTTATCAGACTGATGTTGA", "TTAATGCTAATCGTGATAGGGGT",
          "TAGCAGCACGTAAATATTGGCG", "TAAGGCACGCGGTGAATGCC", "TGGAATGTAAAGAAGTATGTAT"]


def reverse_complement(sequence):
    return sequence[::-1].translate(str.maketrans("ACGT", "TGCA"))


def mutate(sequence, positions):
    """The same sequence with the letter at each position replaced by the next one of A, C, G, T (always different)."""
    letters = list(sequence)
    for position in positions:
        letters[position] = "ACGT"[("ACGT".index(letters[position]) + 1) % 4]
    return "".join(letters)


def random_sequence(rng, length):
    return "".join(rng.choice("ACGT") for _ in range(length))


def build_grouped_table():
    """98 pairs of 7 miRNAs. Returns (table, planted): `planted` = two pairs of similar but not identical sites.

    Every miRNA has 7 sites that hold its own 8mer (so the canonical seed rule works): they are its positives
    (label 1). The negatives (label 0) of a miRNA are sites of OTHER miRNAs. So every site is a positive for
    one miRNA and a negative for some others, as in the real data, and the groups of rows with the same site
    have both labels. 49 different sites; the planted pairs make it 47 groups of similar sites:
    site 1 of miRNA 0 is its site 0 moved by 3 nt (47 identical letters), and site 1 of miRNA 1 is its
    site 0 with 2 changed letters (outside the 8mer).
    """
    rng = random.Random(5)
    sites = []
    for mirna in MIRNAS:
        motif = reverse_complement(mirna[1:8]) + "A"
        sites.append([random_sequence(rng, 20) + motif + random_sequence(rng, 22) for _ in range(7)])
    sites[0][1] = sites[0][0][3:] + "ACG"
    sites[1][1] = mutate(sites[1][0], [4, 14])
    rows = []
    for m, mirna in enumerate(MIRNAS):
        for k in range(14):
            j = k // 2
            if k % 2 == 1:
                site, label = sites[m][j], 1
            else:   # a site of another miRNA (never its own: (m + 1 + j % 6) % 7 is not m)
                site, label = sites[(m + 1 + j % 6) % 7][j % 7], 0
            rows.append((f"train_{len(rows)}", mirna, site, label))
    table = pd.DataFrame(rows, columns=["sample_id", "noncodingRNA", "gene", "label"])
    return table, [(sites[0][0], sites[0][1]), (sites[1][0], sites[1][1])]


@pytest.fixture
def grouped_table():
    return build_grouped_table()[0]


@pytest.fixture
def planted_similar_sites():
    return build_grouped_table()[1]
