"""Shared data loading and the common train/validation split.

Every model must use get_split(), so that all of us evaluate on exactly the
same validation rows.

Only the official TRAIN file is handled here. The official test file is
deliberately not downloaded or loaded anywhere in this module.
Only the columns noncodingRNA, gene and label are ever read (never Nunique).
"""
import hashlib
import urllib.request
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Zenodo record 20540907 (miRBench datasets)
TRAIN_FILE = "AGO2_CLASH_Hejret2023_train.tsv.gz"
TRAIN_URL = "https://zenodo.org/records/20540907/files/" + TRAIN_FILE + "?download=1"
# md5 copied from the record page https://zenodo.org/records/20540907
TRAIN_MD5 = "55f1fbc97234cb3747ca7480b2ef70c6"

INPUT_COLUMNS = ["noncodingRNA", "gene", "label"]

SEED = 42
VALIDATION_FRACTION = 0.20

# Same rules as the course notebook
MIRNA_MIN_LENGTH = 1
MIRNA_MAX_LENGTH = 28
GENE_LENGTH = 50
ALPHABET_PATTERN = "[ACGT]+"


def file_md5(path):
    """Return the md5 hex digest of a file."""
    md5 = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            md5.update(chunk)
    return md5.hexdigest()


def download_train(data_dir=DATA_DIR):
    """Download the train file if needed and return its path.

    A file that is already there is reused only if its md5 matches Zenodo.
    A download with a wrong md5 is an error, we never continue with it.
    """
    data_dir = Path(data_dir)
    path = data_dir / TRAIN_FILE
    if path.exists() and file_md5(path) == TRAIN_MD5:
        return path

    data_dir.mkdir(parents=True, exist_ok=True)
    part = path.with_name(TRAIN_FILE + ".part")
    urllib.request.urlretrieve(TRAIN_URL, part)
    downloaded_md5 = file_md5(part)
    if downloaded_md5 != TRAIN_MD5:
        part.unlink()
        raise ValueError(
            f"md5 of the downloaded file is {downloaded_md5}, "
            f"but Zenodo says {TRAIN_MD5}"
        )
    part.replace(path)
    return path


def check(bad_rows, message):
    """Raise ValueError if any row is bad (bad_rows is a True/False Series)."""
    if bad_rows.any():
        raise ValueError(f"{bad_rows.sum()} rows: {message}")


def validate_train(df):
    """Check the train table. Return it with label as int, or raise ValueError."""
    missing = [c for c in INPUT_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    df = df[INPUT_COLUMNS].copy()

    check(df.isna().any(axis=1), "has empty values (NaN)")

    # label must be 0 or 1 and both classes must exist
    if df["label"].dtype == bool:
        df["label"] = df["label"].astype(int)
    check(~df["label"].isin([0, 1]), "label is not 0 or 1")
    df["label"] = df["label"].astype(int)
    if df["label"].nunique() != 2:
        raise ValueError("label must contain both 0 and 1")

    # sequences: length and alphabet
    mirna = df["noncodingRNA"].astype(str)
    gene = df["gene"].astype(str)
    check(~mirna.str.len().between(MIRNA_MIN_LENGTH, MIRNA_MAX_LENGTH),
          f"noncodingRNA length is not {MIRNA_MIN_LENGTH}-{MIRNA_MAX_LENGTH} nt")
    check(gene.str.len() != GENE_LENGTH, f"gene length is not {GENE_LENGTH} nt")
    check(~mirna.str.fullmatch(ALPHABET_PATTERN), "noncodingRNA has letters other than A/C/G/T")
    check(~gene.str.fullmatch(ALPHABET_PATTERN), "gene has letters other than A/C/G/T")

    # the same miRNA + gene pair must not appear twice
    check(df.duplicated(subset=["noncodingRNA", "gene"]), "duplicate miRNA+gene pair")
    return df


def load_train(data_dir=DATA_DIR):
    """Load the train table: sample_id, noncodingRNA, gene, label.

    sample_id is train_<row>, where <row> is the 0-based row of the original
    file (without the header).
    """
    path = download_train(data_dir)
    df = pd.read_csv(path, sep="\t", compression="gzip", usecols=INPUT_COLUMNS)
    df = validate_train(df)
    df.insert(0, "sample_id", "train_" + df.index.astype(str))
    return df


def get_split(data_dir=DATA_DIR):
    """Return (train, validation): the shared split used by every model.

    Same as in the course notebook: 20% of each label, seed 42.
    Both tables are sorted by their original row.
    """
    df = load_train(data_dir)
    validation = df.groupby("label").sample(frac=VALIDATION_FRACTION, random_state=SEED)
    train = df.drop(validation.index)
    return (train.sort_index().reset_index(drop=True),
            validation.sort_index().reset_index(drop=True))


def write_validation_answers(validation, path):
    """Write the answers file (sample_id,label) for a validation table."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    validation[["sample_id", "label"]].to_csv(path, index=False)
