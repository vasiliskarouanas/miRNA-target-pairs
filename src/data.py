"""Shared data loading and the common train/validation split.

Every model must use get_split(), so that all of us evaluate on exactly the
same validation rows.

The official test file is downloaded and loaded ONLY by load_test(), and
load_test() is called ONLY by src/final_test.py, which is run once, by both
of us together, after the models are frozen (WORKFLOW.md point 7).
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
TEST_FILE = "AGO2_CLASH_Hejret2023_test.tsv.gz"
TEST_URL = "https://zenodo.org/records/20540907/files/" + TEST_FILE + "?download=1"
# md5 copied from the same record page (also in https://zenodo.org/api/records/20540907)
TEST_MD5 = "224fe08e101b6997ebae54090664c9f7"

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


def download(file_name, url, expected_md5, data_dir=DATA_DIR):
    """Download a file if needed and return its path.

    A file that is already there is reused only if its md5 matches Zenodo.
    A download with a wrong md5 is an error, we never continue with it.
    """
    data_dir = Path(data_dir)
    path = data_dir / file_name
    if path.exists() and file_md5(path) == expected_md5:
        return path

    data_dir.mkdir(parents=True, exist_ok=True)
    part = path.with_name(file_name + ".part")
    urllib.request.urlretrieve(url, part)
    downloaded_md5 = file_md5(part)
    if downloaded_md5 != expected_md5:
        part.unlink()
        raise ValueError(
            f"md5 of the downloaded file is {downloaded_md5}, "
            f"but Zenodo says {expected_md5}"
        )
    part.replace(path)
    return path


def download_train(data_dir=DATA_DIR):
    """Download the train file if needed and return its path."""
    return download(TRAIN_FILE, TRAIN_URL, TRAIN_MD5, data_dir)


def download_test(data_dir=DATA_DIR):
    """Download the official TEST file if needed and return its path. Only load_test() calls this."""
    return download(TEST_FILE, TEST_URL, TEST_MD5, data_dir)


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


def check_no_shared_pairs(train, test):
    """Raise ValueError if any (miRNA, site) pair of `test` is also in `train` (as the course notebook asserts)."""
    train_pairs = set(zip(train["noncodingRNA"], train["gene"]))
    shared = sum(pair in train_pairs for pair in zip(test["noncodingRNA"], test["gene"]))
    if shared:
        raise ValueError(f"{shared} rows: the (noncodingRNA, gene) pair of the test row is also in train")


def load_test(data_dir=DATA_DIR):
    """Load the official TEST table: sample_id, noncodingRNA, gene, label.

    ONLY for src/final_test.py, run once together after the models are frozen.
    Same checks as the train file; sample_id is test_<row>, the 0-based row of
    the original file (without the header). The file is refused if any of its
    (miRNA, site) pairs is also in the official train file (all its rows,
    train and validation).
    """
    path = download_test(data_dir)
    df = pd.read_csv(path, sep="\t", compression="gzip", usecols=INPUT_COLUMNS)
    df = validate_train(df)   # the same checks as for the train file
    check_no_shared_pairs(load_train(data_dir), df)
    df.insert(0, "sample_id", "test_" + df.index.astype(str))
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


def write_answers(table, path):
    """Write the answers file (sample_id,label) for a validation or test table."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table[["sample_id", "label"]].to_csv(path, index=False)


def write_validation_answers(validation, path):
    """Write the answers file (sample_id,label) for a validation table."""
    write_answers(validation, path)
