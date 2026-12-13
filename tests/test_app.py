"""Headless tests of the Streamlit app (streamlit.testing)."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app" / "app.py")
pytestmark = pytest.mark.skipif(not (Path(APP).parents[1] / "models" / "ensemble.joblib").exists(),
                                reason="run run_all.py first")


def run_for(subject_id):
    at = AppTest.from_file(APP, default_timeout=180).run()
    sel = at.selectbox[0]
    opt = [o for o in sel.options if o.startswith(f"SUBJECT_ID {subject_id} ")][0]
    sel.select(opt).run()
    assert not at.exception, at.exception
    return at


def banner(at):
    return [m.value for m in at.markdown if "border-radius" in m.value][0]


def test_disclaimer_shown():
    at = AppTest.from_file(APP, default_timeout=180).run()
    assert any("Research prototype. Not a medical diagnosis." in e.value for e in at.error)


@pytest.mark.parametrize("sid,decision", [
    (184, "LOW risk"), (2, "HIGH risk"), (3, "Further Medical Evaluation Required")])
def test_three_decisions(sid, decision):
    at = run_for(sid)
    assert at.session_state["last_result"]["decision"] == decision
    assert decision in banner(at)


def test_deferred_note_when_models_disagree():
    at = run_for(3)
    assert any("different class" in w.value for w in at.warning)


def test_he4_missing_warning():
    at = run_for(68)
    assert any("HE4 is missing" in w.value for w in at.warning)


def test_neu_missing_warning():
    at = run_for(339)          # hold-out patient with NEU blank in the raw data
    assert "NEU" in at.session_state["last_result"]["missing"]
    assert any("NEU is missing" in w.value for w in at.warning)


def test_editing_a_value_changes_prediction():
    at = run_for(184)
    p0 = at.session_state["last_result"]["p"]
    at.number_input(key="s184_HE4").set_value(900.0).run()
    assert not at.exception
    assert at.session_state["last_result"]["p"] > p0
