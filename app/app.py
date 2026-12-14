"""Streamlit demo app. Research prototype. Not a medical diagnosis.
Run from the project root:  streamlit run app/app.py"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

from src import config as C
from src.data import load_split
from src.device import OLED_H, OLED_W, DeviceError, VirtualDevice
from src.patients import PatientError, PatientStore, template_csv
from src.predict import features, predict
from src.uncertainty import DEFER, HIGH, LOW

KEY_FEATURES = ["HE4", "CA125", "CEA", "AFP", "CA19-9", "NEU", "Age", "Menopause"]
COLOURS = {HIGH: "#c62828", LOW: "#2e7d32", DEFER: "#e69500"}

st.set_page_config(page_title="Ovarian tumour risk (research prototype)", layout="wide")


REQUIRED = [C.MODELS_DIR / "ensemble.joblib", C.MODELS_DIR / "xgboost.joblib",
            C.MODELS_DIR / "thresholds.json", C.TABLES_DIR / "holdout_ensemble.csv",
            C.TABLES_DIR / "table2_cv.csv", C.FIGURES_DIR / "fig2_roc.png"]


@st.cache_resource(show_spinner=False)
def ensure_artifacts():
    """First start on a fresh machine (e.g. a cloud host): build models from data/raw once."""
    if all(f.exists() for f in REQUIRED):
        return True
    import subprocess
    with st.spinner("First start: training the models from the raw data (about 4-5 minutes). "
                    "This happens only once."):
        r = subprocess.run([sys.executable, str(ROOT / "run_all.py")], cwd=ROOT,
                           capture_output=True, text=True)
    if r.returncode != 0 or not all(f.exists() for f in REQUIRED):
        st.error("Building the models failed:\n\n" + (r.stdout + r.stderr)[-3000:])
        st.stop()
    return True


ensure_artifacts()


@st.cache_data
def holdout_samples():
    _, _, X_hold, y_hold, _, ids = load_split()
    df = X_hold.copy()
    df.insert(0, C.ID_COL, ids)
    df["recorded"] = np.where(y_hold == 1, "malignant", "benign")
    return df


def number_or_none(v):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else float(v)


def patient_inputs(base: dict, key: str) -> dict:
    """Editable inputs. Blank = missing (NaN)."""
    vals = {}
    st.subheader("Key features")
    cols = st.columns(4)
    for i, f in enumerate(KEY_FEATURES):
        with cols[i % 4]:
            if f == "Menopause":
                opts = ["blank", "0 (no)", "1 (yes)"]
                cur = base.get(f)
                idx = 0 if number_or_none(cur) is None else (1 if cur == 0 else 2)
                choice = st.selectbox(f, opts, index=idx, key=f"{key}_{f}")
                vals[f] = np.nan if choice == "blank" else float(choice[0])
            else:
                v = st.number_input(f, value=number_or_none(base.get(f)), format="%.3f",
                                    key=f"{key}_{f}", placeholder="blank (missing)")
                vals[f] = np.nan if v is None else v
    with st.expander("Other features (40)"):
        others = [f for f in features() if f not in KEY_FEATURES]
        cols = st.columns(5)
        for i, f in enumerate(others):
            with cols[i % 5]:
                v = st.number_input(f, value=number_or_none(base.get(f)), format="%.3f",
                                    key=f"{key}_{f}", placeholder="blank")
                vals[f] = np.nan if v is None else v
    return vals


def waterfall_figure(result):
    plt.figure()
    shap.plots.waterfall(result["shap_explanation"], max_display=12, show=False)
    fig = plt.gcf()
    fig.suptitle("SHAP, single XGBoost model (log-odds)", y=1.02)
    return fig


def show_result(r):
    colour = COLOURS[r["decision"]]
    st.markdown(f"<div style='padding:14px;border-radius:8px;background:{colour};color:white;"
                f"font-size:1.5em;font-weight:600'>{r['decision']}</div>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    c1.metric("p (ensemble mean, malignant)", f"{r['p']:.3f}")
    c2.metric("s (ensemble SD)", f"{r['s']:.3f}")
    c3.metric("tau / s_max", f"{r['tau']:.2f} / {r['s_max']:.3f}")
    reasons = []
    if max(r["p"], 1 - r["p"]) < r["tau"]:
        reasons.append(f"max(p, 1-p) = {max(r['p'], 1 - r['p']):.3f} < tau")
    if r["s"] > r["s_max"]:
        reasons.append(f"s = {r['s']:.3f} > s_max (the 25 models disagree)")
    if reasons:
        st.info("Deferred because " + " and ".join(reasons) + ".")
    if "HE4" in r["missing"]:
        st.warning("HE4 is missing. In this dataset missing HE4 occurs only in malignant "
                   "patients, so the model treats it as a strong malignant signal.")
    if "NEU" in r["missing"]:
        st.warning("NEU is missing. Missing NEU pushes the model towards benign (50% of benign "
                   "but 1.2% of malignant patients had NEU missing). Interpret with care.")
    if (r["xgb_p"] >= 0.5) != (r["p"] >= 0.5):
        st.warning(f"The SHAP plot explains the single XGBoost model (p = {r['xgb_p']:.3f}), "
                   f"which puts this patient in a different class from the 25-model ensemble "
                   f"(p = {r['p']:.3f}).")
    st.pyplot(waterfall_figure(r), clear_figure=True)
    st.caption(f"Single XGBoost p = {r['xgb_p']:.3f}. Missing features: "
               f"{', '.join(r['missing']) or 'none'}.")


def get_device():
    if "device" not in st.session_state:
        st.session_state["device"] = VirtualDevice()
        st.session_state["last_sent"] = None
    return st.session_state["device"]


def oled_svg(state, scale=3):
    """Draw the 128x64 OLED from the device state (blank if none)."""
    w, h = OLED_W * scale, OLED_H * scale
    parts = [f"<svg width='{w}' height='{h}' viewBox='0 0 {OLED_W} {OLED_H}' "
             f"xmlns='http://www.w3.org/2000/svg' style='background:#000;border:6px solid #1a1a2e;"
             f"border-radius:4px'>", f"<rect width='{OLED_W}' height='{OLED_H}' fill='#000'/>"]
    if state is not None:
        for x, y, size, text in state.oled:
            parts.append(
                f"<text x='{x}' y='{y + 7 * size}' font-family='monospace' font-size='{8 * size}' "
                f"fill='#e8f4ff' textLength='{len(text) * 6 * size}' lengthAdjust='spacingAndGlyphs'>"
                f"{text}</text>")
    parts.append("</svg>")
    return "".join(parts)


def led_svg(state):
    r, g, b = (state.r, state.g, state.b) if state else (40, 40, 40)
    glow = f"filter: drop-shadow(0 0 14px rgb({r},{g},{b}));" if state else ""
    return (f"<svg width='70' height='70' style='{glow}'><circle cx='35' cy='35' r='26' "
            f"fill='rgb({r},{g},{b})' stroke='#444' stroke-width='3'/></svg>")


def device_panel(result):
    dev = get_device()
    st.subheader("Virtual device")
    st.caption("No hardware. A software ESP32 stand-in using the same serial protocol. "
               "Everything below is drawn from the device's STATE reply.")
    c1, c2 = st.columns(2)
    if c1.button("Connect", disabled=dev.connected, width='stretch', key="dev_connect"):
        dev.connect()
        st.session_state["last_sent"] = None
    if c2.button("Disconnect", disabled=not dev.connected, width='stretch',
                 key="dev_disconnect"):
        dev.disconnect()
        st.session_state["last_sent"] = None

    if dev.connected:
        msg = (result["device_label"], round(result["p"], 3), round(result["s"], 3))
        if msg != st.session_state["last_sent"]:
            try:
                dev.send(*msg)
            except DeviceError as e:
                st.error(f"Device error: {e}")
            st.session_state["last_sent"] = msg

    state = dev.read_state()
    st.markdown(f"**Status:** {'Connected (virtual)' if dev.connected else 'Disconnected'}")
    st.markdown("**OLED 128x64**", help="Exact text the board shows")
    st.markdown(oled_svg(state), unsafe_allow_html=True)
    l1, l2 = st.columns([1, 3])
    with l1:
        st.markdown("**RGB LED**")
        st.markdown(led_svg(state), unsafe_allow_html=True)
    with l2:
        st.markdown("**GPIO**")
        if state:
            rows = [{"GPIO": pin, "LED": v["colour"], "duty": v["duty"], "level": v["level"],
                     "avg V": v["volts"]} for pin, v in state.gpio.items()]
        else:
            rows = [{"GPIO": pin, "LED": c, "duty": 0, "level": "LOW", "avg V": 0.0}
                    for pin, c in ((25, "R"), (26, "G"), (27, "B"))]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch')
    st.markdown("**Serial log** (TX = app to device, RX = device to app)")
    lines = [f"{e.time} {e.direction}  {e.text}" for e in dev.log[-20:]]
    st.code("\n".join(lines) or "(empty)", language=None)
    st.session_state["device_state"] = state


def patient_report(result, vals, recorded=None, patient_name="Entered patient") -> str:
    """Plain-text report in the style of a printed system output."""
    def v(f):
        x = vals.get(f)
        return "blank (missing)" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:g}"
    line = "=" * 50
    out = [line, "OVARIAN TUMOUR RISK REPORT (research prototype)", line, "",
           f"PATIENT: {patient_name}", "-" * 50]
    out += [f"{f:<10} {v(f)}" for f in KEY_FEATURES]
    out += ["", "MODEL ANALYSIS", "-" * 50,
            f"Malignancy probability (ensemble mean p): {result['p'] * 100:.1f}%",
            f"Model disagreement (ensemble SD s):       {result['s']:.3f}",
            f"Thresholds: tau {result['tau']:.2f}, s_max {result['s_max']:.3f}",
            f"Single XGBoost probability:               {result['xgb_p'] * 100:.1f}%",
            f"Missing features: {', '.join(result['missing']) or 'none'}", "",
            f"FINAL RESULT: {result['decision'].upper()}"]
    if recorded:
        out.append(f"(Recorded label in dataset: {recorded})")
    out += ["", C.DISCLAIMER, line]
    return "\n".join(out)


@st.cache_data
def holdout_tables():
    preds = pd.read_csv(C.TABLES_DIR / "holdout_predictions.csv")
    t3 = pd.read_csv(C.TABLES_DIR / "table3_holdout.csv")
    t2 = pd.read_csv(C.TABLES_DIR / "table2_cv.csv")
    ens = pd.read_csv(C.TABLES_DIR / "holdout_ensemble.csv")
    rc = pd.read_csv(C.TABLES_DIR / "table4_risk_coverage.csv")
    return preds, t3, t2, ens, rc


def confusion_figure(cm, title):
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    ax.imshow(cm, cmap="Blues")
    for (r, c), n in np.ndenumerate(cm):
        ax.text(c, r, str(n), ha="center", va="center", fontsize=18,
                color="white" if n > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], ["Benign", "Malignant"])
    ax.set_yticks([0, 1], ["Benign", "Malignant"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual (recorded)")
    ax.set_title(title, fontsize=10)
    fig.text(0.5, 0.005, C.DISCLAIMER, ha="center", fontsize=7, color="gray")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return fig


def class_report(y, pred) -> pd.DataFrame:
    from sklearn.metrics import precision_recall_fscore_support
    pr, rc, f1, sup = precision_recall_fscore_support(y, pred, labels=[0, 1], zero_division=0,
                                                     average=None)
    df = pd.DataFrame({"class": ["Benign", "Malignant"], "precision": pr, "recall": rc,
                       "f1-score": f1, "support": sup})
    acc = (np.asarray(y) == np.asarray(pred)).mean()
    for c in ("precision", "recall", "f1-score"):
        df[c] = df[c].map(lambda v: f"{v:.3f}")
    df["support"] = df["support"].astype(str)
    df.loc[len(df)] = ["accuracy", "", "", f"{acc:.3f}", str(len(y))]
    return df


def accuracy_figure(t2, t3):
    models = list(t3["model"])
    x = np.arange(len(models))
    fig, ax = plt.subplots(figsize=(7, 4))
    cv = t2.set_index("model").loc[models]
    ax.bar(x - 0.2, cv["accuracy_mean"], 0.4, yerr=cv["accuracy_sd"], capsize=4,
           label="5x5 CV accuracy (279 dev., mean ± SD)", color="#90caf9")
    ho = t3.set_index("model").loc[models]
    err = np.vstack([ho["accuracy"] - ho["accuracy_lo"], ho["accuracy_hi"] - ho["accuracy"]])
    ax.bar(x + 0.2, ho["accuracy"], 0.4, yerr=err, capsize=4,
           label="Hold-out accuracy (70, 95% CI)", color="#1565c0")
    for xi, v in zip(x + 0.2, ho["accuracy"]):
        ax.text(xi, 0.52, f"{v:.3f}", ha="center", color="white", fontsize=9)
    ax.set_xticks(x, models)
    ax.set_ylim(0.5, 1.12)
    ax.set_ylabel("Accuracy")
    ax.set_title("Model accuracy on real patient data")
    ax.legend(loc="upper center", ncol=2, fontsize=8, frameon=False)
    fig.text(0.5, 0.005, C.DISCLAIMER, ha="center", fontsize=7, color="gray")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return fig


def performance_tab():
    st.subheader("How well the models do on patients they never saw")
    st.caption("Real data: Lu et al. public dataset, 349 patients. Models trained on 279, "
               "tested once on the 70 hold-out patients. No synthetic data.")
    try:
        preds, t3, t2, ens, rc = holdout_tables()
    except FileNotFoundError:
        st.warning("Results not found. Run `python run_all.py` first.")
        return
    choice = st.radio("Model", ["Ensemble (used for the decision)", "XGBoost", "RF", "SVM", "DNN"],
                      horizontal=True, key="perf_model")
    if choice.startswith("Ensemble"):
        y, p = ens["y"].to_numpy(), ens["p"].to_numpy()
    else:
        y, p = preds["y"].to_numpy(), preds[choice].to_numpy()
    pred = (p >= 0.5).astype(int)
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y, pred, labels=[0, 1])
    c1, c2 = st.columns([1, 1], gap="large")
    with c1:
        st.markdown("**Confusion matrix (hold-out, threshold 0.5)**")
        st.pyplot(confusion_figure(cm, f"{choice.split(' (')[0]}, n = 70"), clear_figure=True)
    with c2:
        st.markdown("**Classification report**")
        st.dataframe(class_report(y, pred), hide_index=True, width='stretch')
        tn, fp, fn, tp = cm.ravel()
        st.caption(f"TP {tp}, FN {fn}, FP {fp}, TN {tn}. Malignant = positive.")
        if choice.startswith("Ensemble"):
            n_def = int((ens["decision"] == "Further Medical Evaluation Required").sum())
            st.info(f"With the uncertainty rule, {n_def} of 70 patients get "
                    f"'Further Medical Evaluation Required' instead of a label.")
    st.markdown("**Accuracy graph**")
    st.pyplot(accuracy_figure(t2, t3), clear_figure=True)
    r1, r2 = st.columns(2, gap="large")
    with r1:
        st.markdown("**ROC curves (hold-out)**")
        roc = C.FIGURES_DIR / "fig2_roc.png"
        if roc.exists():
            st.image(str(roc), width='stretch')
    with r2:
        st.markdown("**Risk-coverage (ensemble, hold-out)**")
        show = rc[["tau", "retained", "deferred", "accuracy_retained"]].rename(
            columns={"accuracy_retained": "accuracy on kept"}).round(3)
        st.dataframe(show, hide_index=True, width='stretch')
        st.caption("Higher tau defers more patients and makes fewer mistakes on the rest.")
    st.markdown("**Training-curve note:** the notebook's per-epoch accuracy plot is not shown; "
                "the hold-out and cross-validation results above are the honest measure.")


def prediction_tab():
    samples = holdout_samples()
    source = st.radio("Input", ["Hold-out sample patient", "Upload one-row CSV"], horizontal=True,
                      key="quick_source")
    base, key, recorded, name = {}, "none", None, "Uploaded patient"
    if source == "Hold-out sample patient":
        labels = [f"SUBJECT_ID {i} (recorded {r})" for i, r in
                  zip(samples[C.ID_COL], samples["recorded"])]
        qp = st.query_params.get("patient")      # optional ?patient=<SUBJECT_ID> link
        ids = [str(i) for i in samples[C.ID_COL]]
        start = ids.index(qp) if qp in ids else 0
        pick = st.selectbox("Hold-out patient (never used for training)", labels, index=start,
                            key="holdout_pick")
        row = samples.iloc[labels.index(pick)]
        base = row[features()].to_dict()
        key, recorded = f"s{row[C.ID_COL]}", row["recorded"]
        name = f"hold-out SUBJECT_ID {row[C.ID_COL]}"
    else:
        up = st.file_uploader("CSV with one patient row and feature columns", type="csv")
        if up is None:
            return None
        df = pd.read_csv(up)
        if len(df) != 1:
            st.error(f"The CSV must have exactly one row; it has {len(df)}.")
            return None
        unknown = [c for c in df.columns if c not in features() and c not in
                   (C.ID_COL, C.RAW_LABEL_COL, C.LABEL_COL)]
        if unknown:
            st.error(f"Unknown columns: {unknown}")
            return None
        base = df.iloc[0].to_dict()
        key = f"u{abs(hash(up.name + str(up.size)))}"

    vals = patient_inputs(base, key)
    st.divider()
    result = predict(vals)
    st.session_state["last_result"] = result
    left, right = st.columns([3, 2], gap="large")
    with left:
        show_result(result)
        if recorded:
            st.caption(f"Recorded label for this hold-out patient: {recorded}.")
        report = patient_report(result, vals, recorded, name)
        st.session_state["last_report"] = report
        with st.expander("Patient report (text)", expanded=True):
            st.text(report)
            st.download_button("Download report (.txt)", report,
                               file_name="ovarian_risk_report.txt", mime="text/plain")
    with right:
        device_panel(result)
    return result


def _app_password():
    pw = os.environ.get("APP_PASSWORD")
    if pw:
        return pw
    try:
        return st.secrets.get("APP_PASSWORD")
    except Exception:  # no secrets file
        return None


@st.cache_resource
def patient_store(root: str):
    return PatientStore(root)


def patient_space_tab():
    st.subheader("Patient space")
    st.caption("Each patient gets a separate folder: their uploaded raw-data files, the test "
               "records read from them, and every prediction made. " + C.DISCLAIMER)
    st.warning("Privacy: files are stored on the computer that runs this app. On the online demo "
               "anyone with the link can open this tab and storage is wiped when the app restarts. "
               "Use patient codes (e.g. PT-017), not real names, and only anonymised data.")
    pw = _app_password()
    if pw and not st.session_state.get("patients_unlocked"):
        entered = st.text_input("Password for the patient space", type="password", key="pw_in")
        if entered and entered == pw:
            st.session_state["patients_unlocked"] = True
            st.rerun()
        elif entered:
            st.error("Wrong password.")
        return
    from src import patients as _P
    store = patient_store(str(os.environ.get("OVARIAN_PATIENT_DIR") or _P.PATIENT_DIR))
    feats = features()

    pid = st.session_state.get("open_patient")
    ids = {p["id"] for p in store.list_patients()}
    if pid not in ids:
        pid = st.session_state["open_patient"] = None
    if pid is None:
        patients_list(store, feats)
    else:
        patient_page(store, feats, pid)


def _open(pid):
    st.session_state["open_patient"] = pid


def _date_label(stamp: str) -> str:
    try:
        return pd.Timestamp(stamp).strftime("%d %b %Y")
    except (ValueError, TypeError):
        return "Unknown date"


def patients_list(store, feats):
    """The Patients page: every patient, grouped by the date they were created."""
    left, right = st.columns([1, 2.4], gap="large")
    with left:
        with st.form("new_patient", clear_on_submit=True):
            st.markdown("**New patient**")
            name = st.text_input("Patient name or code", key="np_name")
            year = st.number_input("Year of birth (optional)", min_value=1900, max_value=2100,
                                   value=None, step=1, key="np_year")
            notes = st.text_area("Notes (optional)", key="np_notes", height=68)
            if st.form_submit_button("Create patient"):
                try:
                    pid = store.create_patient(name, year, notes)
                    st.session_state["open_patient"] = pid
                    st.session_state["pt_msg"] = f"Created {pid}: {name.strip()}"
                    st.rerun()
                except PatientError as e:
                    st.error(str(e))
        st.download_button("Download upload template (.csv)", template_csv(feats),
                           file_name="patient_upload_template.csv", mime="text/csv",
                           key="tmpl_dl")

    with right:
        patients = store.list_patients()
        st.markdown(f"### Patients ({len(patients)})")
        if not patients:
            st.info("No patients yet. Create one on the left.")
            return
        c1, c2 = st.columns([2, 1])
        q = c1.text_input("Search by name, code or ID", key="pt_search",
                          placeholder="e.g. PT-017 or P0003").strip().lower()
        order = c2.selectbox("Sort", ["Newest first", "Oldest first", "Name A-Z",
                                      "Last activity"], key="pt_sort")
        if q:
            patients = [p for p in patients if q in p["name"].lower() or q in p["id"].lower()]
        if order == "Name A-Z":
            patients.sort(key=lambda p: p["name"].lower())
        elif order == "Last activity":
            patients.sort(key=lambda p: p["last_activity"], reverse=True)
        else:
            patients.sort(key=lambda p: p["created"], reverse=order == "Newest first")
        if not patients:
            st.info("No patient matches that search.")
            return

        def row(p):
            cols = st.columns([1, 2.2, 1, 2, 2.4, 1.1], vertical_alignment="center")
            cols[0].markdown(f"`{p['id']}`")
            cols[1].markdown(f"**{p['name']}**")
            cols[2].caption(f"{p['records']} rec.")
            cols[3].caption(f"Last upload: {p['last_upload'][:16] or 'none'}")
            res = p["last_result"]
            icon = {"HIGH risk": "🔴", "LOW risk": "🟢"}.get(res, "🟠" if res else "")
            cols[4].caption(f"{icon} {res}" if res else "No prediction yet")
            cols[5].button("Open", key=f"open_{p['id']}", on_click=_open, args=(p["id"],))

        if order in ("Newest first", "Oldest first"):
            groups = {}
            for p in patients:
                groups.setdefault(_date_label(p["created"]), []).append(p)
            for day, ps in groups.items():
                st.markdown(f"**{day}** · {len(ps)} patient{'s' if len(ps) > 1 else ''}")
                with st.container(border=True):
                    for p in ps:
                        row(p)
        else:
            with st.container(border=True):
                for p in patients:
                    row(p)


def patient_page(store, feats, pid):
    """One patient's own page: uploads, records, predictions, history."""
    st.button("← Back to all patients", key="back_to_list", on_click=_open, args=(None,))
    msg = st.session_state.pop("pt_msg", None)
    if msg:
        st.success(msg)
    prof = store.profile(pid)
    st.markdown(f"### {prof['id']}: {prof['name']}")
    st.caption(f"Created {prof['created']}"
               + (f" · born {prof['birth_year']}" if prof.get("birth_year") else "")
               + (f" · {prof['notes']}" if prof.get("notes") else ""))
    left, right = st.columns([1, 1.3], gap="large")
    with left:
        st.markdown("**Upload raw data file**")
        up = st.file_uploader("CSV or Excel, one row per test, columns named like the "
                              "template (HE4, CA125, Age ...). Censored values such as >5000 "
                              "are fine; blank = not measured.", type=["csv", "xlsx"],
                              key=f"up_{pid}")
        saved = st.session_state.setdefault("saved_uploads", set())
        if up is not None and (pid, up.file_id) in saved:
            st.caption(f"{up.name} is already saved to this patient.")
        elif up is not None and st.button("Save file to this patient", key=f"save_{pid}"):
            try:
                new_ids, warns = store.add_upload(pid, up.name, up.getvalue(), feats)
                saved.add((pid, up.file_id))
                st.session_state["upload_msg"] = (
                    f"Stored {up.name}: {len(new_ids)} record(s) added ({', '.join(new_ids)}).",
                    warns)
                st.rerun()
            except PatientError as e:
                st.error(str(e))
        msg = st.session_state.pop("upload_msg", None)
        if msg:
            st.success(msg[0])
            for w in msg[1]:
                st.warning(w)

        recs = store.records(pid)
        st.markdown(f"**Test records ({len(recs)})**")
        if recs.empty:
            st.info("No records yet. Upload a file above.")
            return
        show = recs[["record_id", "uploaded_at", "source_file"] + KEY_FEATURES].copy()
        show["missing values"] = recs[feats].isna().sum(axis=1)
        st.dataframe(show, hide_index=True, width='stretch')

    with right:
        rid = st.selectbox("Record to analyse", recs["record_id"].tolist(),
                           index=len(recs) - 1, key=f"rec_{pid}")
        if st.button("Run prediction and save to history", type="primary", key=f"run_{pid}"):
            row = store.record(pid, rid)
            vals = {f: (np.nan if pd.isna(row.get(f)) else float(row.get(f))) for f in feats}
            res = predict(vals)
            store.save_prediction(pid, rid, res)
            st.session_state["patient_result"] = (pid, rid, res, vals)
        pr = st.session_state.get("patient_result")
        if pr and pr[0] == pid:
            _, prid, res, vals = pr
            st.markdown(f"**Result for {pid} / {prid}**")
            show_result(res)
            rep = patient_report(res, vals, None, f"{pid} {prof['name']}, record {prid}")
            st.download_button("Download report (.txt)", rep,
                               file_name=f"{pid}_{prid}_report.txt", mime="text/plain",
                               key=f"rep_{pid}_{prid}")

        hist = store.predictions(pid)
        st.markdown(f"**Prediction history ({len(hist)})**")
        if not hist.empty:
            st.dataframe(hist.iloc[::-1], hide_index=True, width='stretch')
        with st.expander(f"Stored files ({len(store.uploads(pid))})"):
            for i, fname in enumerate(store.uploads(pid)):
                st.download_button(fname, store.upload_bytes(pid, fname), file_name=fname,
                                   key=f"file_{pid}_{i}")


def main():
    st.title("Ovarian tumour risk: benign vs malignant")
    st.error(C.DISCLAIMER)
    tab0, tab1, tab2 = st.tabs(["Patient space", "Quick prediction", "Model performance"])
    with tab0:
        patient_space_tab()
    with tab1:
        result = prediction_tab()
    with tab2:
        performance_tab()
    st.error(C.DISCLAIMER)
    return result


main()
