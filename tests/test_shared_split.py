"""The models of mirtar use the SAME split as src/data.py (20% of each label, seed 42), so their validation
scores are comparable with the other models of the repository.

Needs the official train file in data/ (the tests never download anything: without it the test is skipped).
"""
import pytest

from mirtar import data as petros_data
from mirtar.splits import split_train_validation
from src import data as shared

TRAIN_PATH = shared.DATA_DIR / shared.TRAIN_FILE


@pytest.mark.skipif(not TRAIN_PATH.exists(), reason="train file not in data/ (the tests do not download it)")
def test_stratified_split_is_the_shared_split():
    shared_train, shared_validation = shared.get_split()
    train, validation = split_train_validation(petros_data.load_train(), "stratified")
    assert sorted(validation["sample_id"]) == sorted(shared_validation["sample_id"])
    assert sorted(train["sample_id"]) == sorted(shared_train["sample_id"])
    # same labels and same texts behind the same ids
    ours = validation.set_index("sample_id").sort_index()
    theirs = shared_validation.set_index("sample_id").sort_index()
    assert (ours["label"] == theirs["label"]).all()
    assert (ours["mirna"] == theirs["noncodingRNA"]).all()
    assert (ours["target"] == theirs["gene"]).all()
