import pandas as pd
import pytest

from src.data import feature_columns, load_clean
from src.patients import PatientError, PatientStore, parse_upload

FEATS = feature_columns(load_clean())


@pytest.fixture
def store(tmp_path):
    return PatientStore(tmp_path)


def csv_bytes(rows):
    return pd.DataFrame(rows).to_csv(index=False).encode()


def test_create_and_list(store):
    a = store.create_patient("Patient A", 1975, "first")
    b = store.create_patient("Patient B")
    assert (a, b) == ("P0001", "P0002")
    assert [p["name"] for p in store.list_patients()] == ["Patient A", "Patient B"]
    with pytest.raises(PatientError):
        store.create_patient("  ")
    with pytest.raises(PatientError):
        store.create_patient("X", 1800)


def test_upload_is_stored_in_that_patients_space(store):
    a = store.create_patient("A")
    b = store.create_patient("B")
    ids, warns = store.add_upload(a, "visit1.csv",
                                  csv_bytes([{"HE4": "934.1", "CA125": ">5000", "Age": 61}]), FEATS)
    assert ids == ["R001"]
    rec = store.record(a, "R001")
    assert rec["HE4"] == 934.1 and rec["CA125"] == 5000.0 and rec["Age"] == 61
    assert pd.isna(rec["NEU"])
    assert any("count as missing" in w for w in warns)
    assert len(store.uploads(a)) == 1 and store.uploads(b) == []
    assert len(store.records(b)) == 0
    stored = store.uploads(a)[0]
    assert store.upload_bytes(a, stored).startswith(b"HE4")


def test_multiple_rows_and_second_upload(store):
    a = store.create_patient("A")
    store.add_upload(a, "two.csv", csv_bytes([{"HE4": 40}, {"HE4": 50}]), FEATS)
    ids, _ = store.add_upload(a, "three.csv", csv_bytes([{"HE4": 60}]), FEATS)
    assert ids == ["R003"]
    assert store.records(a)["record_id"].tolist() == ["R001", "R002", "R003"]


def test_raw_dataset_format_accepted(store):
    raw = {"SUBJECT_ID": 2, "TYPE": 0, "CA72-4": 6.4, "HE4": "47.56\t", "AFP": "1.50\t"}
    df, warns = parse_upload("raw.csv", csv_bytes([raw]), FEATS)
    assert df.loc[0, "HE4"] == 47.56 and df.loc[0, "AFP"] == 1.5
    assert not any("unknown" in w.lower() for w in warns)


@pytest.mark.parametrize("name,content,msg", [
    ("a.txt", b"HE4\n1\n", "csv or .xlsx"),
    ("a.csv", b"", "empty"),
    ("a.csv", b"foo,bar\n1,2\n", "None of the columns"),
])
def test_bad_files(name, content, msg):
    with pytest.raises(PatientError, match=msg):
        parse_upload(name, content, FEATS)


def test_text_value_reported(store):
    df, warns = parse_upload("a.csv", csv_bytes([{"HE4": "high"}]), FEATS)
    assert pd.isna(df.loc[0, "HE4"])
    assert any("high" in w for w in warns)


def test_prediction_history(store):
    a = store.create_patient("A")
    store.add_upload(a, "v.csv", csv_bytes([{"HE4": 900}]), FEATS)
    store.save_prediction(a, "R001", {"decision": "HIGH risk", "p": 0.9, "s": 0.01,
                                      "tau": 0.5, "s_max": 0.19, "missing": ["NEU"]})
    h = store.predictions(a)
    assert h["decision"].tolist() == ["HIGH risk"] and h["missing"].tolist() == ["NEU"]
    with pytest.raises(PatientError):
        store.save_prediction(a, "R999", {"decision": "x", "p": 0, "s": 0, "tau": 0.5, "s_max": 0.2})


def test_bad_ids_rejected(store):
    with pytest.raises(PatientError):
        store.records("../etc")
    with pytest.raises(PatientError):
        store.records("P9999")


def test_upload_name_sanitised(store):
    a = store.create_patient("A")
    store.add_upload(a, "../../evil name.csv", csv_bytes([{"HE4": 1}]), FEATS)
    assert store.uploads(a)[0].endswith("_evil_name.csv")


def test_list_shows_last_upload_and_result(store):
    pid = store.create_patient("PT-1")
    p = store.list_patients()[0]
    assert p["last_upload"] == "" and p["last_result"] == "" and p["last_activity"] == p["created"]
    store.add_upload(pid, "a.csv", b"HE4,CA125\n900,>2000\n", FEATS)
    store.save_prediction(pid, "R001", {"decision": "HIGH risk", "p": 0.99, "s": 0.01,
                                        "tau": 0.5, "s_max": 0.19, "missing": []})
    p = store.list_patients()[0]
    assert p["last_upload"] and p["last_result"] == "HIGH risk" and p["last_activity"] >= p["created"]


def test_load_sample_patients_uses_real_holdout_rows(tmp_path):
    from src import config as C
    from src.patients import PatientStore, load_sample_patients
    import json, pandas as pd
    feats = [c for c in pd.read_csv(C.CLEAN_CSV, nrows=1).columns if c not in ("SUBJECT_ID", "y")]
    store = PatientStore(tmp_path)
    made = load_sample_patients(store, feats)
    assert len(made) == 4
    hold = set(json.loads(C.SPLIT_JSON.read_text())["holdout"])
    clean = pd.read_csv(C.CLEAN_CSV).set_index("SUBJECT_ID")
    for pid in made:
        sid = int(store.profile(pid)["name"].split("-")[1])
        assert sid in hold
        rec = store.records(pid)
        assert "y" not in rec.columns and "SUBJECT_ID" not in rec.columns
        assert float(rec["Age"].iloc[0]) == float(clean.loc[sid, "Age"])
    assert load_sample_patients(store, feats) == []          # no duplicates
