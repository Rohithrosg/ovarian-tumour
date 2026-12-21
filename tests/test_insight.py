"""Insight helpers: real data only, development set only, deterministic."""
import numpy as np
import pytest

from src import config as C
from src.data import load_split

pytestmark = pytest.mark.skipif(not (C.MODELS_DIR / "ensemble.joblib").exists(),
                                reason="run run_all.py first")


def test_nearest_cases_come_from_development_set_only():
    from src import insight
    X_dev, _, _, _, dev_ids, hold_ids = load_split()
    row = X_dev.iloc[0].to_dict()
    near = insight.nearest_cases(row, k=5)
    ids = {c["subject_id"] for c in near["cases"]}
    assert ids <= set(int(i) for i in dev_ids) and not ids & set(int(i) for i in hold_ids)
    assert near["cases"][0]["distance"] == pytest.approx(0.0, abs=1e-9)   # itself is nearest
    assert near["cases"][0]["subject_id"] == int(dev_ids[0])
    assert 0 <= near["n_malignant"] <= 5


def test_percentile_context_ranges_and_blanks():
    from src import insight
    ctx = insight.percentile_context({"HE4": 1e9, "CA125": np.nan, "Age": 0.0})
    by = {c["feature"]: c for c in ctx}
    assert by["HE4"]["percentile"] == 100.0 and by["Age"]["percentile"] == 0.0
    assert "CA125" not in by                       # blank values are skipped, not invented


def test_plain_summary_has_disclaimer_and_votes():
    from src.predict import predict
    from src import insight
    X_dev = load_split()[0]
    vals = X_dev.iloc[0].to_dict()
    r = predict(vals)
    assert len(r["votes_xgb"]) == 25 and len(r["votes_dnn"]) == 5
    assert np.isclose(np.mean(r["votes_xgb"]), r["p_ens"], atol=1e-6)
    assert np.isclose(np.mean(r["votes_dnn"]), r["p"], atol=1e-4)
    text = insight.plain_summary(r, vals)
    assert text[-1] == C.DISCLAIMER and any("XGBoost" in t for t in text)
