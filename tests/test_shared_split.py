"""The models of mirtar use the SAME split as src/data.py (20% of each label, seed 42), so their validation
scores are comparable with the other models of the repository.

The first test always runs (synthetic table, no file, no network). The second one uses the real train file and is
skipped when it is not in data/; it never downloads anything (the download is switched off inside the test).
"""
import urllib.request

import pytest

from mirtar import data as petros_data
from mirtar.splits import split_train_validation
from mirtar.testing import synthetic_pairs
from src import data as shared

TRAIN_PATH = shared.DATA_DIR / shared.TRAIN_FILE


def same_rows(ours, theirs):
    assert sorted(ours["sample_id"]) == sorted(theirs["sample_id"])
    a, b = ours.set_index("sample_id").sort_index(), theirs.set_index("sample_id").sort_index()
    assert (a["label"] == b["label"]).all()
    assert (a["mirna"] == b["noncodingRNA"]).all()
    assert (a["target"] == b["gene"]).all()


def test_stratified_split_is_the_shared_split_on_a_synthetic_table(monkeypatch):
    table = synthetic_pairs(500)
    monkeypatch.setattr(shared, "load_train", lambda data_dir=None: table.rename(columns={"mirna": "noncodingRNA", "target": "gene"}))
    shared_train, shared_validation = shared.get_split()
    train, validation = split_train_validation(table, "stratified")
    same_rows(validation, shared_validation)
    same_rows(train, shared_train)


@pytest.mark.skipif(not TRAIN_PATH.exists(), reason="train file not in data/ (the tests do not download it)")
def test_stratified_split_is_the_shared_split_on_the_real_file(monkeypatch):
    def no_network(*args, **kwargs):
        raise AssertionError("this test must not download anything (wrong md5 of data/?)")
    monkeypatch.setattr(urllib.request, "urlretrieve", no_network)
    shared_train, shared_validation = shared.get_split()
    train, validation = split_train_validation(petros_data.load_train(), "stratified")
    same_rows(validation, shared_validation)
    same_rows(train, shared_train)
