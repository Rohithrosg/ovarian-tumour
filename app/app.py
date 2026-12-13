"""Streamlit demo app. Research prototype. Not a medical diagnosis.
Run from the project root:  streamlit run app/app.py"""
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
from src.predict import features, predict
from src.uncertainty import DEFER, HIGH, LOW

KEY_FEATURES = ["HE4", "CA125", "CEA", "AFP", "CA19-9", "NEU", "Age", "Menopause"]
COLOURS = {HIGH: "#c62828", LOW: "#2e7d32", DEFER: "#e69500"}

st.set_page_config(page_title="Ovarian tumour risk (research prototype)", layout="wide")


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
    if c1.button("Connect", disabled=dev.connected, use_container_width=True):
        dev.connect()
        st.session_state["last_sent"] = None
    if c2.button("Disconnect", disabled=not dev.connected, use_container_width=True):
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
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.markdown("**Serial log** (TX = app to device, RX = device to app)")
    lines = [f"{e.time} {e.direction}  {e.text}" for e in dev.log[-20:]]
    st.code("\n".join(lines) or "(empty)", language=None)
    st.session_state["device_state"] = state


def main():
    st.title("Ovarian tumour risk: benign vs malignant")
    st.error(C.DISCLAIMER)

    samples = holdout_samples()
    source = st.radio("Input", ["Hold-out sample patient", "Upload one-row CSV"], horizontal=True)
    base, key, recorded = {}, "none", None
    if source == "Hold-out sample patient":
        labels = [f"SUBJECT_ID {i} (recorded {r})" for i, r in
                  zip(samples[C.ID_COL], samples["recorded"])]
        qp = st.query_params.get("patient")      # optional ?patient=<SUBJECT_ID> link
        ids = [str(i) for i in samples[C.ID_COL]]
        start = ids.index(qp) if qp in ids else 0
        pick = st.selectbox("Hold-out patient (never used for training)", labels, index=start)
        row = samples.iloc[labels.index(pick)]
        base = row[features()].to_dict()
        key, recorded = f"s{row[C.ID_COL]}", row["recorded"]
    else:
        up = st.file_uploader("CSV with one patient row and feature columns", type="csv")
        if up is None:
            st.stop()
        df = pd.read_csv(up)
        if len(df) != 1:
            st.error(f"The CSV must have exactly one row; it has {len(df)}.")
            st.stop()
        unknown = [c for c in df.columns if c not in features() and c not in
                   (C.ID_COL, C.RAW_LABEL_COL, C.LABEL_COL)]
        if unknown:
            st.error(f"Unknown columns: {unknown}")
            st.stop()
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
    with right:
        device_panel(result)
    st.error(C.DISCLAIMER)
    return result


main()
