"""Headless tests of the Streamlit app (streamlit.testing)."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app" / "app.py")
pytestmark = pytest.mark.skipif(not (Path(APP).parents[1] / "models" / "ensemble.joblib").exists(),
                                reason="run run_all.py first")


@pytest.fixture(autouse=True)
def _patient_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("OVARIAN_PATIENT_DIR", str(tmp_path / "patients"))
    import src.patients as P
    monkeypatch.setattr(P, "PATIENT_DIR", tmp_path / "patients")


def run_for(subject_id):
    at = AppTest.from_file(APP, default_timeout=180).run()
    sel = at.selectbox(key="holdout_pick")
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


def test_device_panel_follows_state_reply():
    at = run_for(2)                                   # HIGH
    assert "Virtual device" in [h.value for h in at.subheader]
    assert at.session_state["device_state"] is None   # not connected yet
    at.button(key="dev_connect").click().run()        # Connect
    st_ = at.session_state["device_state"]
    assert (st_.label, st_.r, st_.g, st_.b) == ("HIGH", 255, 0, 0)
    log = at.code[-1].value
    assert "TX  HIGH,0.998,0.001" in log and "RX  STATE,HIGH,255,0,0" in log
    # new prediction -> device updated again
    sel = at.selectbox(key="holdout_pick")
    sel.select([o for o in sel.options if o.startswith("SUBJECT_ID 3 ")][0]).run()
    st_ = at.session_state["device_state"]
    assert (st_.label, st_.r, st_.g, st_.b) == ("DEFER", 255, 120, 0)
    at.button(key="dev_disconnect").click().run()     # Disconnect
    assert at.session_state["device_state"] is None


def test_patient_report_text():
    at = run_for(3)
    rep = at.session_state["last_report"]
    assert "FINAL RESULT: FURTHER MEDICAL EVALUATION REQUIRED" in rep
    assert "Research prototype. Not a medical diagnosis." in rep
    assert "HE4" in rep and "33.0%" in rep


def test_performance_tab_renders():
    at = AppTest.from_file(APP, default_timeout=180).run()
    assert not at.exception
    texts = " ".join(c.value for c in at.caption)
    assert "TP 28, FN 6, FP 1, TN 35" in texts          # ensemble on hold-out
    at.radio(key="perf_model").set_value("XGBoost").run()
    texts = " ".join(c.value for c in at.caption)
    assert "TP 29, FN 5, FP 1, TN 35" in texts          # matches table3


def test_patient_space_create_upload_predict(tmp_path):
    from src.patients import PatientStore
    at = AppTest.from_file(APP, default_timeout=180).run()
    at.text_input(key="np_name").input("PT-017")
    at.button[0].click().run()          # form submit = first button rendered
    assert not at.exception
    assert any("Created P0001" in s.value for s in at.success)
    # upload a file through the store the app uses, then run a prediction in the app
    store = PatientStore(tmp_path / "patients")
    row = {"HE4": "934.1", "CA125": ">2000", "NEU": "76.5", "Age": "61", "CEA": "2.46", "AFP": "34.24"}
    store.add_upload("P0001", "visit.csv", (",".join(row) + "\n" + ",".join(row.values()) + "\n").encode(),
                     __import__("src.predict", fromlist=["features"]).features())
    at.run()
    at.button(key="run_P0001").click().run()
    assert not at.exception
    pid, rid, res, _ = at.session_state["patient_result"]
    assert (pid, rid) == ("P0001", "R001") and res["decision"] in ("HIGH risk", "LOW risk",
                                                                  "Further Medical Evaluation Required")
    assert len(store.predictions("P0001")) == 1


def test_patients_page_list_open_back_search(tmp_path):
    from src.patients import PatientStore
    store = PatientStore(tmp_path / "patients")
    a = store.create_patient("PT-017")
    b = store.create_patient("PT-018")
    at = AppTest.from_file(APP, default_timeout=180).run()
    assert not at.exception
    assert any("Patients (2)" in m.value for m in at.markdown)
    assert any("PT-017" in m.value for m in at.markdown) and any("PT-018" in m.value for m in at.markdown)
    at.button(key=f"open_{b}").click().run()            # open one patient's page
    assert at.session_state["open_patient"] == b
    assert any(f"{b}: PT-018" in m.value for m in at.markdown)
    assert not any("Patients (2)" in m.value for m in at.markdown)
    at.button(key="back_to_list").click().run()          # back to the list
    assert at.session_state["open_patient"] is None
    at.button(key=f"open_{a}").click().run()             # and into another patient
    assert any(f"{a}: PT-017" in m.value for m in at.markdown)
    at.button(key="back_to_list").click().run()
    at.text_input(key="pt_search").input("018").run()   # search filters the list
    names = " ".join(m.value for m in at.markdown)
    assert "PT-018" in names and "PT-017" not in names
