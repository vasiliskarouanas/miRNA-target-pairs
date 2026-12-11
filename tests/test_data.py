"""Tests for src/data.py.

All tests are offline (small made-up tables, fake downloads), except the group
"the real split", which runs only if the train file is already in data/. The
official test file is never downloaded by these tests.
"""
import gzip
import hashlib
import random
import urllib.request
from pathlib import Path

import pandas as pd
import pytest

from src import data


def make_table(n=10):
    """A small valid table: n different miRNA+gene pairs, labels 0/1 alternating."""
    rng = random.Random(0)
    rows = []
    for i in range(n):
        mirna = "".join(rng.choice("ACGT") for _ in range(22))
        gene = "".join(rng.choice("ACGT") for _ in range(50))
        rows.append((mirna, gene, i % 2))
    return pd.DataFrame(rows, columns=["noncodingRNA", "gene", "label"])


# ---------- validity checks (offline) ----------

def test_valid_table_passes():
    result = data.validate_train(make_table())
    assert list(result.columns) == data.INPUT_COLUMNS
    assert pd.api.types.is_integer_dtype(result["label"])


def test_other_columns_are_dropped():
    df = make_table()
    df["Nunique"] = 1
    assert "Nunique" not in data.validate_train(df).columns


def test_boolean_label_is_converted_to_int():
    df = make_table()
    df["label"] = df["label"].astype(bool)
    result = data.validate_train(df)
    assert pd.api.types.is_integer_dtype(result["label"])
    assert set(result["label"]) == {0, 1}


def set_first_row(column, value):
    """Return a function that puts a bad value in the first row."""
    def change(df):
        df.loc[0, column] = value
    return change


def copy_row_1_into_row_0(df):
    df.loc[0, ["noncodingRNA", "gene"]] = df.loc[1, ["noncodingRNA", "gene"]]


def drop_gene_column(df):
    df.drop(columns="gene", inplace=True)


def make_one_class(df):
    df["label"] = 0


bad_tables = {
    "missing column": (drop_gene_column, "missing columns"),
    "empty gene (NaN)": (set_first_row("gene", None), "empty values"),
    "label 2": (set_first_row("label", 2), "label is not 0 or 1"),
    "only one class": (make_one_class, "both 0 and 1"),
    "empty miRNA": (set_first_row("noncodingRNA", ""), "noncodingRNA length"),
    "miRNA of 29 nt": (set_first_row("noncodingRNA", "A" * 29), "noncodingRNA length"),
    "gene of 49 nt": (set_first_row("gene", "A" * 49), "gene length"),
    "gene of 51 nt": (set_first_row("gene", "A" * 51), "gene length"),
    "U in gene": (set_first_row("gene", "U" * 50), "gene has letters"),
    "lowercase miRNA": (set_first_row("noncodingRNA", "a" * 22), "noncodingRNA has letters"),
    "N in miRNA": (set_first_row("noncodingRNA", "N" + "A" * 21), "noncodingRNA has letters"),
    "duplicate pair": (copy_row_1_into_row_0, "duplicate"),
}


@pytest.mark.parametrize("change, message", bad_tables.values(), ids=bad_tables.keys())
def test_bad_table_is_rejected(change, message):
    df = make_table()
    change(df)
    with pytest.raises(ValueError, match=message):
        data.validate_train(df)


def test_miRNA_of_1_and_28_nt_are_allowed():
    df = make_table()
    df.loc[0, "noncodingRNA"] = "A"
    df.loc[1, "noncodingRNA"] = "C" * 28
    data.validate_train(df)


# ---------- download and md5 (offline, the download is replaced by a fake) ----------

def fake_download(content):
    def urlretrieve(url, filename):
        Path(filename).write_bytes(content)
    return urlretrieve


def test_download_with_wrong_md5_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(urllib.request, "urlretrieve", fake_download(b"not the real file"))
    with pytest.raises(ValueError, match="md5"):
        data.download_train(tmp_path)
    assert list(tmp_path.iterdir()) == []  # no bad file left behind


def test_download_with_right_md5_is_saved(tmp_path, monkeypatch):
    content = b"hello"
    monkeypatch.setattr(data, "TRAIN_MD5", hashlib.md5(content).hexdigest())
    monkeypatch.setattr(urllib.request, "urlretrieve", fake_download(content))
    path = data.download_train(tmp_path)
    assert path == tmp_path / data.TRAIN_FILE
    assert path.read_bytes() == content


def test_existing_file_with_right_md5_is_not_downloaded_again(tmp_path, monkeypatch):
    content = b"hello"
    (tmp_path / data.TRAIN_FILE).write_bytes(content)
    monkeypatch.setattr(data, "TRAIN_MD5", hashlib.md5(content).hexdigest())

    def must_not_be_called(url, filename):
        raise AssertionError("downloaded again")

    monkeypatch.setattr(urllib.request, "urlretrieve", must_not_be_called)
    assert data.download_train(tmp_path) == tmp_path / data.TRAIN_FILE


# ---------- answers file (offline) ----------

def test_write_validation_answers(tmp_path):
    validation = pd.DataFrame({
        "sample_id": ["train_3", "train_7"],
        "noncodingRNA": ["A", "C"],
        "gene": ["A", "C"],
        "label": [1, 0],
    })
    path = tmp_path / "some_model" / "validation_answers.csv"
    data.write_validation_answers(validation, path)
    assert path.read_text().splitlines() == ["sample_id,label", "train_3,1", "train_7,0"]


# ---------- the real split (only if the train file is already in data/) ----------

needs_train_file = pytest.mark.skipif(
    not (data.DATA_DIR / data.TRAIN_FILE).exists(),
    reason="train file is not in data/ (call get_split() once to download it)",
)

# sha256 of the validation sample_ids (train_<row>, joined by newlines).
# This golden value was computed once from get_split(). It also equals the ids
# picked by the notebook's groupby('label').sample(frac=0.20, random_state=42).
# If this test fails, the shared validation set has changed: tell the team.
EXPECTED_VALIDATION_SHA256 = "ee96ff0ce906bd4e48ffa1bf19a65be7bdd3ec787d906da19034c3c7617e533b"


@pytest.fixture(scope="module")
def real_data():
    train, validation = data.get_split()
    return data.load_train(), train, validation


@needs_train_file
def test_split_sizes(real_data):
    everything, train, validation = real_data
    assert len(train) + len(validation) == len(everything)
    for label, count in everything["label"].value_counts().items():
        assert (validation["label"] == label).sum() == round(0.20 * count)


@needs_train_file
def test_split_keeps_the_label_ratio(real_data):
    everything, train, validation = real_data
    share = everything["label"].mean()
    assert abs(train["label"].mean() - share) < 0.001
    assert abs(validation["label"].mean() - share) < 0.001


@needs_train_file
def test_sample_ids(real_data):
    everything, train, validation = real_data
    assert list(validation.columns) == ["sample_id", "noncodingRNA", "gene", "label"]
    assert validation["sample_id"].str.startswith("train_").all()
    assert not set(train["sample_id"]) & set(validation["sample_id"])
    assert set(train["sample_id"]) | set(validation["sample_id"]) == set(everything["sample_id"])


@needs_train_file
def test_validation_ids_are_the_same_as_always(real_data):
    _, _, validation = real_data
    ids = "\n".join(validation["sample_id"])
    assert hashlib.sha256(ids.encode()).hexdigest() == EXPECTED_VALIDATION_SHA256


# ---------- the official test file (offline, the download is replaced by a fake) ----------

def test_test_file_constants_are_the_zenodo_record():
    # values copied from https://zenodo.org/records/20540907 (also in its API, /api/records/20540907)
    assert data.TEST_FILE == "AGO2_CLASH_Hejret2023_test.tsv.gz"
    assert data.TEST_URL == "https://zenodo.org/records/20540907/files/AGO2_CLASH_Hejret2023_test.tsv.gz?download=1"
    assert data.TEST_MD5 == "224fe08e101b6997ebae54090664c9f7"
    assert data.TRAIN_MD5 == "55f1fbc97234cb3747ca7480b2ef70c6"   # the same page shows this one for train


def gz_tsv(table):
    """The bytes of a gzipped TSV file, like the Zenodo files (an extra Nunique column, which must never be read)."""
    return gzip.compress(table.assign(Nunique=7).to_csv(sep="\t", index=False).encode())


def make_test_table(n=6):
    """n pairs that are NOT in make_table() (another random seed), labels alternating."""
    rng = random.Random(1)
    rows = [("".join(rng.choice("ACGT") for _ in range(21)), "".join(rng.choice("ACGT") for _ in range(50)), i % 2)
            for i in range(n)]
    return pd.DataFrame(rows, columns=["noncodingRNA", "gene", "label"])


@pytest.fixture
def fake_zenodo(monkeypatch):
    """Serve fake train and test files by URL, with matching md5s; record every URL asked for."""
    files = {}
    asked = []

    def serve(train, test):
        files[data.TRAIN_URL] = gz_tsv(train)
        files[data.TEST_URL] = gz_tsv(test)
        monkeypatch.setattr(data, "TRAIN_MD5", hashlib.md5(files[data.TRAIN_URL]).hexdigest())
        monkeypatch.setattr(data, "TEST_MD5", hashlib.md5(files[data.TEST_URL]).hexdigest())

    def urlretrieve(url, filename):
        asked.append(url)
        Path(filename).write_bytes(files[url])

    monkeypatch.setattr(urllib.request, "urlretrieve", urlretrieve)
    return serve, asked


def test_download_test_with_wrong_md5_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(urllib.request, "urlretrieve", fake_download(b"not the real file"))
    with pytest.raises(ValueError, match="md5"):
        data.download_test(tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_load_test(tmp_path, fake_zenodo):
    serve, asked = fake_zenodo
    train, test = make_table(10), make_test_table(6)
    serve(train, test)
    result = data.load_test(tmp_path)
    assert list(result.columns) == ["sample_id", "noncodingRNA", "gene", "label"]   # Nunique is not read
    assert result["sample_id"].tolist() == [f"test_{i}" for i in range(6)]
    pd.testing.assert_frame_equal(result.drop(columns="sample_id"), test)
    assert pd.api.types.is_integer_dtype(result["label"])
    assert sorted(asked) == sorted([data.TEST_URL, data.TRAIN_URL])                 # train is read for the check
    assert (tmp_path / data.TEST_FILE).exists()


# Through a TSV file two cases are caught earlier, with another message: a missing column by read_csv
# (usecols), and an empty miRNA is read back as an empty value (NaN). load_train behaves the same way.
FILE_MESSAGES = {"missing column": "Usecols", "empty miRNA": "empty values"}


@pytest.mark.parametrize("name", bad_tables.keys())
def test_load_test_applies_the_same_checks_as_train(name, tmp_path, fake_zenodo):
    change, message = bad_tables[name]
    message = FILE_MESSAGES.get(name, message)
    serve, _ = fake_zenodo
    test = make_test_table(6)
    change(test)
    serve(make_table(10), test)
    with pytest.raises(ValueError, match=message):
        data.load_test(tmp_path)


def test_load_test_refuses_a_pair_that_is_in_train(tmp_path, fake_zenodo):
    serve, _ = fake_zenodo
    train, test = make_table(10), make_test_table(6)
    test.loc[2, ["noncodingRNA", "gene"]] = train.loc[5, ["noncodingRNA", "gene"]]
    serve(train, test)
    with pytest.raises(ValueError, match=r"1 rows: the \(noncodingRNA, gene\) pair"):
        data.load_test(tmp_path)


def test_shared_pairs_need_the_same_mirna_and_the_same_site():
    train = pd.DataFrame({"noncodingRNA": ["AAA", "CCC"], "gene": ["G1", "G2"]})
    # the same miRNA with another site, and the same site with another miRNA: allowed
    data.check_no_shared_pairs(train, pd.DataFrame({"noncodingRNA": ["AAA", "TTT"], "gene": ["G2", "G1"]}))
    with pytest.raises(ValueError, match="2 rows"):
        data.check_no_shared_pairs(train, pd.DataFrame({"noncodingRNA": ["CCC", "AAA", "TTT"],
                                                        "gene": ["G2", "G1", "G1"]}))


def test_get_split_never_downloads_the_test_file(tmp_path, fake_zenodo):
    serve, asked = fake_zenodo
    serve(make_table(20), make_test_table(6))
    data.get_split(tmp_path)
    assert asked == [data.TRAIN_URL]
    assert not (tmp_path / data.TEST_FILE).exists()


def test_write_answers_for_a_test_table(tmp_path):
    test = pd.DataFrame({"sample_id": ["test_0", "test_1"], "noncodingRNA": ["A", "C"], "gene": ["A", "C"],
                         "label": [0, 1]})
    path = tmp_path / "m" / "test_answers.csv"
    data.write_answers(test, path)
    assert path.read_text().splitlines() == ["sample_id,label", "test_0,0", "test_1,1"]
