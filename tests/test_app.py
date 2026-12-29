"""Headless tests of the Streamlit app (streamlit.testing)."""
import time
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
    # tests never open a real COM port, even on a PC with an ESP32 plugged in
    monkeypatch.setattr("src.device.list_serial_ports", lambda: [])


def app(page="Patients", **params):
    at = AppTest.from_file(APP, default_timeout=180)
    at.session_state["nav"] = page
    at.session_state["dev_mode"] = "Virtual device"   # never open a real COM port in tests
    at.session_state["auth"] = {"email": "tester@example.org", "start": time.time(),
                                "last": time.time()}
    for k, v in params.items():
        at.query_params[k] = v
    return at.run()


def run_for(subject_id):
    at = app("Quick check")
    sel = at.selectbox(key="holdout_pick")
    opt = [o for o in sel.options if o.startswith(f"SUBJECT_ID {subject_id} ")][0]
    sel.select(opt).run()
    assert not at.exception, at.exception
    return at


def banner(at):
    return [m.value for m in at.markdown if "class='risk'" in m.value][0]


@pytest.mark.parametrize("page", ["Patients", "Quick check", "Model performance", "About"])
def test_every_page_renders_with_disclaimer(page):
    at = app(page)
    assert not at.exception
    assert any("Research prototype. Not a medical diagnosis." in m.value for m in at.markdown)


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
    assert "Device" in [h.value for h in at.subheader]
    assert at.session_state["device_state"] is None   # not connected yet
    at.button(key="dev_connect").click().run()        # Connect
    st_ = at.session_state["device_state"]
    assert (st_.label, st_.r, st_.g, st_.b) == ("HIGH", 255, 0, 0)
    log = at.code[-1].value
    r = at.session_state["last_result"]
    assert f"TX  HIGH,{r['p']:.3f},{r['s']:.3f}" in log and "RX  STATE,HIGH,255,0,0" in log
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
    r = at.session_state["last_result"]
    assert "HE4" in rep and f"{r['p'] * 100:.1f}%" in rep   # the shown probability, not a fixed number


def test_performance_tab_renders():
    at = app("Model performance")
    assert not at.exception
    texts = " ".join(c.value for c in at.caption)
    assert "TP 28, FN 6, FP 1, TN 35" in texts          # ensemble on hold-out
    at.radio(key="perf_model").set_value("XGBoost").run()
    texts = " ".join(c.value for c in at.caption)
    assert "TP 29, FN 5, FP 1, TN 35" in texts          # matches table3


def test_patient_create_upload_predict(tmp_path):
    from src.patients import PatientStore
    at = app()
    assert any("No patients yet" in m.value for m in at.markdown)
    at.button(key="new_patient_btn").click().run()      # opens the New patient dialog
    at.text_input(key="np_name").input("PT-017")
    at.button[-1].click().run()                         # dialog's Create patient
    assert not at.exception
    assert at.query_params["pid"] == ["P0001"] or at.query_params["pid"] == "P0001"
    assert any("Created P0001" in s.value for s in at.success)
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


def _listed(at):
    return [b.key[5:] for b in at.button if b.key and b.key.startswith("open_")]


def test_patients_list_open_back_search(tmp_path):
    from src.patients import PatientStore
    store = PatientStore(tmp_path / "patients")
    a = store.create_patient("PT-017")
    b = store.create_patient("PT-018")
    at = app()
    assert not at.exception
    assert _listed(at) == [b, a]                         # newest first
    at.button(key=f"open_{b}").click().run()             # click the patient row
    assert at.query_params["pid"] in (b, [b])
    assert any("PT-018" in m.value and "profile" in m.value for m in at.markdown)
    assert _listed(at) == []
    at.button(key="back_to_list").click().run()          # back to the list
    assert "pid" not in at.query_params
    assert _listed(at) == [b, a]
    at.button(key=f"open_{a}").click().run()             # open another patient
    assert any("PT-017" in m.value and "profile" in m.value for m in at.markdown)
    at.button(key="back_to_list").click().run()
    at.text_input(key="pt_search").input("018").run()   # search filters the list
    assert _listed(at) == [b]
    at = app(pid=a)                                      # a patient's own link (?pid=...)
    assert any("PT-017" in m.value and "profile" in m.value for m in at.markdown)
    at = app(pid="P9999")                                # unknown patient -> list
    assert not at.exception and _listed(at) == [b, a]


def test_patients_list_pages(tmp_path):
    from src.patients import PatientStore
    store = PatientStore(tmp_path / "patients")
    ids = [store.create_patient(f"PT-{i:03d}") for i in range(8)]
    at = app()
    assert len(_listed(at)) == 6 and at.button(key="pt_prev").disabled
    at.button(key="pt_next").click().run()
    assert sorted(_listed(at)) == sorted(ids[:2])        # oldest two on page 2
    at.button(key="pt_prev").click().run()
    assert len(_listed(at)) == 6


@pytest.mark.parametrize("sid,verdict", [(2, "POSITIVE"), (184, "NEGATIVE"), (3, "RECHECK")])
def test_device_views_show_positive_negative(sid, verdict):
    at = run_for(sid)
    assert f"SCREEN {verdict}" in banner(at)                    # result card
    assert f"SCREEN RESULT: {verdict}" in at.session_state["last_report"]
    at.button(key="dev_connect").click().run()
    assert at.session_state["device_state"].verdict == verdict
    for view in ["Device board", "Result screen", "Test strip", "Gauge", "Serial & GPIO"]:
        at.radio(key="dev_view").set_value(view).run()
        assert not at.exception, view
        html = " ".join(m.value for m in at.markdown)
        if view in ("Device board", "Result screen", "Gauge"):
            assert verdict in html, view


def test_patient_tabs_analyse_first_and_ai_tab(tmp_path):
    from src.patients import PatientStore
    at = app()
    at.button(key="new_patient_btn").click().run()
    at.text_input(key="np_name").input("PT-018")
    at.button[-1].click().run()
    assert [t.label for t in at.tabs][:2] == ["Analyse", "AI insights"]
    store = PatientStore(tmp_path / "patients")
    row = {"HE4": "934.1", "CA125": ">2000", "NEU": "76.5", "Age": "61"}
    store.add_upload("P0001", "v.csv", (",".join(row) + "\n" + ",".join(row.values()) + "\n").encode(),
                     __import__("src.predict", fromlist=["features"]).features())
    at.run()
    at.button(key="run_P0001").click().run()
    assert not at.exception
    html = " ".join(m.value for m in at.markdown)
    assert "What each model says" in html and "RULE-BASED" in html and "Most similar" in html


def test_quick_check_has_ai_insights_tab():
    at = app("Quick check")
    assert "AI insights" in [t.label for t in at.tabs]
    assert any("vote-card" in m.value for m in at.markdown)


def _patient_with_two_files(tmp_path):
    from src.patients import PatientStore
    from src.predict import features
    at = app()
    at.button(key="new_patient_btn").click().run()
    at.text_input(key="np_name").input("Rohith")
    at.button[-1].click().run()
    store = PatientStore(tmp_path / "patients")
    for he4 in ("934.1", "20.0"):
        row = {"HE4": he4, "CA125": "30", "NEU": "60", "Age": "50"}
        store.add_upload("P0001", "v.csv", (",".join(row) + "\n" + ",".join(row.values()) + "\n").encode(),
                         features())
    return at, store


def test_files_are_kept_and_any_stored_file_can_be_run(tmp_path):
    from src.patients import PatientStore
    from src.predict import features
    at = app()
    at.button(key="new_patient_btn").click().run()
    at.text_input(key="np_name").input("Rohith")
    at.button[-1].click().run()
    store = PatientStore(tmp_path / "patients")
    mk = lambda he4: "HE4,CA125,NEU,Age\n" + f"{he4},30,60,50\n"
    store.add_upload("P0001", "first.csv", mk("934.1").encode(), features())
    store.add_upload("P0001", "second.csv", mk("20").encode(), features())
    at.run()
    assert not at.exception, at.exception
    html = " ".join(m.value for m in at.markdown)
    assert "first.csv" in html and "second.csv" in html and "Stored files (2 of 30)" in html
    # option 1: latest file
    at.button(key="run_P0001").click().run()
    assert at.session_state["patient_result"][1] == "R002"
    # option 2: pick the previous file from the ordered list
    sel = at.selectbox(key="file_pick_P0001_2")
    assert sel.options[0].startswith("Latest") and sel.options[1].startswith("Previous")
    sel.select(sel.options[1]).run()
    at.button(key="run_P0001").click().run()
    assert not at.exception, at.exception
    assert at.session_state["patient_result"][1] == "R001"
    assert len(store.reports("P0001")) == 2


def test_only_30_files_kept_oldest_dropped(tmp_path):
    from src.patients import MAX_FILES, PatientStore
    from src.predict import features
    s = PatientStore(tmp_path / "p")
    pid = s.create_patient("A")
    f = features()
    for i in range(MAX_FILES + 3):
        s.add_upload(pid, f"f{i}.csv", f"HE4,Age\n{i + 1},50\n".encode(), f)
    recs = s.records(pid)
    names = list(dict.fromkeys(recs["source_file"]))
    assert len(names) == MAX_FILES and names[0].endswith("f3.csv") and names[-1].endswith("f32.csv")
    assert recs["record_id"].is_unique and recs["record_id"].iloc[-1] == "R033"
    assert len(s.uploads(pid)) == MAX_FILES


def test_old_stored_result_and_old_predictions_do_not_crash(tmp_path):
    at, store = _patient_with_two_files(tmp_path)
    # a prediction saved before reports existed (no report file)
    from src.predict import predict
    store.save_prediction("P0001", "R001", predict({"HE4": 934.1, "CA125": 30, "NEU": 60, "Age": 50}))
    at.run()
    assert not at.exception and not at.error, [e.value for e in at.error]
    assert any("Rebuilt from the stored record" in c.value for c in at.caption)
    # a result in the session that lacks the newer fields (made before a redeploy)
    old = predict({"HE4": 934.1, "CA125": 30, "NEU": 60, "Age": 50})
    vals = {"HE4": 934.1, "CA125": 30.0, "NEU": 60.0, "Age": 50.0}
    for k in ("votes_xgb", "votes_dnn"):
        old.pop(k)
    at.session_state["patient_result"] = ("P0001", "R002", old, vals)
    at.run()
    assert not at.exception and not at.error, [e.value for e in at.error]
    assert any("What each model says" in m.value for m in at.markdown)


def test_patients_list_has_no_template_button(tmp_path):
    at, _ = _patient_with_two_files(tmp_path)
    at.query_params.clear()
    at.session_state["nav"] = "Patients"
    at.run()
    assert not [b for b in at.get("download_button") if "template" in str(b.proto.label).lower()]


def test_new_patient_date_of_birth_and_html_in_name(tmp_path):
    import datetime as dt
    from src.patients import PatientStore
    at = app()
    at.button(key="new_patient_btn").click().run()
    at.text_input(key="np_name").input("<b>X</b><script>alert(1)</script>")
    at.date_input(key="np_dob").set_value(dt.date(1990, 3, 5))
    at.text_area(key="np_notes").input("<i>note</i>")
    at.button[-1].click().run()
    assert not at.exception, at.exception
    prof = PatientStore(tmp_path / "patients").profile("P0001")
    assert prof["birth_date"] == "1990-03-05" and prof["birth_year"] == 1990
    html = " ".join(m.value for m in at.markdown if "class='card profile'" in m.value)
    assert "<script>" not in html and "&lt;script&gt;" in html and "Born 05 Mar 1990" in html
    assert "<i>note</i>" not in html


def test_store_rejects_bad_input(tmp_path):
    import pytest
    from src.patients import PatientError, PatientStore
    s = PatientStore(tmp_path / "p")
    for bad in ("", "   ", None):
        with pytest.raises(PatientError):
            s.create_patient(bad)
    with pytest.raises(PatientError):
        s.create_patient("A", birth_date="2999-01-01")
    with pytest.raises(PatientError):
        s.create_patient("A", birth_date="1850-01-01")
    pid = s.create_patient("A", birth_date="2000-02-29")
    assert s.profile(pid)["birth_year"] == 2000
    from src.predict import features
    f = features()
    for name, data in [("e.csv", b""), ("t.txt", b"hello"), ("x.csv", b"foo,bar\n1,2\n"),
                       ("h.csv", b"HE4,CA125\n"), ("b.csv", b"\xff\xfe\x00bad")]:
        with pytest.raises(PatientError):
            s.add_upload(pid, name, data, f)
    ids, warns = s.add_upload(pid, "n.csv", b"HE4,CA125,Age\nabc,>5000,61\n", f)
    assert ids == ["R001"] and any("Non-numeric" in w for w in warns)
    assert s.record(pid, "R001")["CA125"] == 5000


def test_scan_page_handles_fake_and_real_images(tmp_path):
    import io
    import numpy as np
    from PIL import Image
    from src import scan
    assert not scan.analyse_scan(b"not an image").ok
    buf = io.BytesIO()
    Image.fromarray((np.arange(300 * 300).reshape(300, 300) % 256).astype("uint8")).save(buf, "PNG")
    r = scan.analyse_scan(buf.getvalue())
    assert r.ok and r.p is None and "no prediction" in r.message.lower()
    at = app("Scan upload")
    assert not at.exception


def test_analyse_flow_has_no_device_choice_and_beeps_every_run(tmp_path):
    at, _store = _patient_with_two_files(tmp_path)
    at.run()
    assert not at.exception, at.exception
    assert not any(r.key == "dev_mode" for r in at.radio)              # Virtual/Real choice removed
    assert not any(b.key == "dev_connect" for b in at.button)         # no manual Connect either
    for _ in range(3):
        at.button(key="run_P0001").click().run()                      # same file, same result
        assert not at.exception, at.exception
    dev = at.session_state["analyse_screen"]
    sent = [e for e in dev.log
            if e.direction == "TX" and e.text.split(",")[0] in ("LOW", "HIGH", "DEFER")]
    assert len(sent) == 3                                              # one send + beep per click
    assert at.session_state["device_state"] is not None


def test_empty_patient_list_offers_sample_patients():
    at = app("Patients")
    btn = [b for b in at.button if b.key == "load_samples"]
    assert btn, "sample-patients button missing on an empty list"
    btn[0].click()
    at.run()
    assert not at.exception
    assert not [b for b in at.button if b.key == "load_samples"]
    assert "DEMO-" in at.main.markdown[0].value or any("DEMO-" in m.value for m in at.markdown)
