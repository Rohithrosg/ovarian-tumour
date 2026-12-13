import json

import pytest

from src import config as C
from src import data as D


@pytest.fixture(scope="module")
def df():
    d, _ = D.clean(D.load_raw())
    return d


@pytest.fixture(scope="module")
def split(df):
    return D.make_split(df)


def test_rows(df):
    assert len(df) == 349


def test_class_counts(df):
    assert int(df[C.LABEL_COL].sum()) == 171
    assert int((df[C.LABEL_COL] == 0).sum()) == 178


def test_48_features(df):
    feats = D.feature_columns(df)
    assert len(feats) == 48
    assert "CA72-4" not in feats


def test_id_and_type_not_features(df):
    feats = D.feature_columns(df)
    assert C.ID_COL not in feats
    assert C.RAW_LABEL_COL not in feats
    assert C.LABEL_COL not in feats


def test_all_features_numeric(df):
    for c in D.feature_columns(df):
        assert df[c].dtype.kind == "f", c


def test_no_other_non_numeric():
    _, rep = D.clean(D.load_raw())
    assert rep["other_non_numeric"] == {}


def test_split_sizes(split):
    assert len(split["development"]) == 279
    assert len(split["holdout"]) == 70


def test_split_class_counts(df, split):
    y = df.set_index(C.ID_COL)[C.LABEL_COL]
    assert int(y[split["development"]].sum()) == 137
    assert int((y[split["development"]] == 0).sum()) == 142
    assert int(y[split["holdout"]].sum()) == 34
    assert int((y[split["holdout"]] == 0).sum()) == 36


def test_no_id_overlap(split):
    assert not set(split["development"]) & set(split["holdout"])
    assert len(set(split["development"]) | set(split["holdout"])) == 349


def test_saved_split_matches(split):
    if C.SPLIT_JSON.exists():
        assert json.loads(C.SPLIT_JSON.read_text()) == split


def test_censored_parsing():
    assert D._clean_value(">5000.00")[0] == 5000.0
    assert D._clean_value("<0.600")[0] == 0.6
    assert D._clean_value(" 3.58\t")[0] == 3.58
    v, prob = D._clean_value("abc")
    assert prob == "abc"
