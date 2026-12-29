"""Streamlit demo app. Research prototype. Not a medical diagnosis.
Run from the project root:  streamlit run app/app.py"""
import os
import sys
import html as _html
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#cbd5e1", "axes.titleweight": "bold",
                     "font.size": 9, "axes.titlesize": 10})
import numpy as np
import pandas as pd
import shap
import streamlit as st
import streamlit.components.v1 as components

import importlib  # noqa: E402

import src.device  # noqa: E402
import src.patients  # noqa: E402

# Streamlit reruns this file after an update but keeps already-imported modules in memory.
# Reload our own small modules when their file changed, so a redeploy never mixes old and new code.
for _m in (src.device, src.patients):
    _mt = os.path.getmtime(_m.__file__)
    if getattr(_m, "_loaded_mtime", None) not in (None, _mt):
        _m = importlib.reload(_m)
    _m._loaded_mtime = _mt

from src import config as C
from src.data import load_split
from src.device import (OLED_H, OLED_W, VERDICT, DeviceError, SerialDevice, VirtualDevice,
                        list_serial_ports)
from src.web_serial import message_html, web_serial_html
from src.patients import MAX_FILES, PatientError, PatientStore, load_sample_patients, template_csv
from src.predict import features, predict
from src.report_docx import DOCX_MIME, report_to_docx
from src.uncertainty import DEFER, HIGH, LOW

KEY_FEATURES = ["HE4", "CA125", "CEA", "AFP", "CA19-9", "NEU", "Age", "Menopause"]
COLOURS = {HIGH: "#c62828", LOW: "#2e7d32", DEFER: "#e69500"}

st.set_page_config(page_title="Ovarian tumour risk (research prototype)", page_icon="🩺",
                   layout="wide", initial_sidebar_state="expanded")


REQUIRED = [C.MODELS_DIR / "ensemble.joblib", C.MODELS_DIR / "xgboost.joblib",
            C.MODELS_DIR / "thresholds.json", C.TABLES_DIR / "holdout_ensemble.csv",
            C.MODELS_DIR / "dnn_main.joblib",
            C.TABLES_DIR / "table2_cv.csv", C.FIGURES_DIR / "fig2_roc.png",
            C.CLEAN_CSV, C.SPLIT_JSON]


def _artifacts_ok() -> bool:
    """Ready-made models ship with the repo, so a cloud restart starts in seconds. If they are
    missing or cannot be loaded here (other library version or platform), rebuild them."""
    if not all(f.exists() for f in REQUIRED):
        return False
    try:
        from src.predict import _artifacts
        _artifacts()
        return True
    except Exception:
        return False


@st.cache_resource(show_spinner=False)
def ensure_artifacts():
    if _artifacts_ok():
        return True
    import subprocess
    with st.spinner("First start on this machine: building the models from the raw data "
                    "(about 4-5 minutes). This happens only once."):
        r = subprocess.run([sys.executable, str(ROOT / "run_all.py")], cwd=ROOT,
                           capture_output=True, text=True)
    if r.returncode != 0 or not _artifacts_ok():
        st.error("Building the models failed:\n\n" + (r.stdout + r.stderr)[-3000:])
        st.stop()
    return True


from src.auth_ui import require_login, sidebar_account  # noqa: E402

_SIGNED_IN_AS = require_login()   # nothing below runs until the user has signed in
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
    st.markdown("<div class='mini-title'>Key test values</div>", unsafe_allow_html=True)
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
                v = st.number_input(f, value=number_or_none(base.get(f)), format="%g",
                                    key=f"{key}_{f}", placeholder="blank (missing)")
                vals[f] = np.nan if v is None else v
    with st.expander("Other features (40)"):
        others = [f for f in features() if f not in KEY_FEATURES]
        cols = st.columns(5)
        for i, f in enumerate(others):
            with cols[i % 5]:
                v = st.number_input(f, value=number_or_none(base.get(f)), format="%g",
                                    key=f"{key}_{f}", placeholder="blank")
                vals[f] = np.nan if v is None else v
    return vals


def waterfall_figure(result):
    plt.figure()
    shap.plots.waterfall(result["shap_explanation"], max_display=9, show=False)
    fig = plt.gcf()
    fig.set_size_inches(6.4, 3.9)
    for ax in fig.axes:
        ax.tick_params(labelsize=8)
        for t in ax.texts:
            t.set_fontsize(7.5)
    fig.suptitle("Why: SHAP, single XGBoost model (log-odds)", fontsize=9, y=0.995)
    return fig


def show_result(r):
    colour = COLOURS[r["decision"]]
    title = {HIGH: "High risk", LOW: "Low risk"}.get(r["decision"], "Further evaluation")
    sub = {HIGH: "Model points to malignant. Refer for specialist assessment.",
           LOW: "Model points to benign. Follow normal clinical care.",
           }.get(r["decision"], "The models are unsure or disagree. Further Medical Evaluation "
                                "Required.")
    st.markdown(f"""
<div class='risk' style='background:{colour};border-radius:14px'>
  <div><div class='big'>{title} <span class='screen-pill'>SCREEN {VERDICT[r['device_label']]}</span></div>
  <div class='small'>{r['decision']} · {sub}</div></div>
  <div><div class='pct'>{r['p'] * 100:.1f}%</div><div class='pctl'>malignancy probability</div></div>
</div>
<div class='bar'><div class='fill' style='width:{r['p'] * 100:.1f}%;background:{colour}'></div>
<div class='mark' title='0.5 threshold'></div></div>""", unsafe_allow_html=True)
    st.markdown(f"<div class='stats'><div><span>p · DNN</span><b>{r['p']:.3f}</b></div>"
                f"<div><span>p · XGBoost</span><b>{r['p_ens']:.3f}</b></div>"
                f"<div><span>s · spread</span><b>{r['s']:.3f}</b></div>"
                f"<div><span>tau / s_max</span><b>{r['tau']:.2f} / {r['s_max']:.3f}</b></div>"
                f"<div><span>Missing</span><b>{len(r['missing'])}</b></div></div>",
                unsafe_allow_html=True)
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
    if (r["p_ens"] >= 0.5) != (r["p"] >= 0.5):
        st.info(f"The DNN (p = {r['p']:.3f}) and the XGBoost ensemble (p = {r['p_ens']:.3f}) "
                f"are on opposite sides of 0.5, so the case is deferred.")
    if (r["xgb_p"] >= 0.5) != (r["p"] >= 0.5):
        st.warning(f"The SHAP plot explains the single XGBoost model (p = {r['xgb_p']:.3f}), "
                   f"which puts this patient in a different class from the main DNN "
                   f"(p = {r['p']:.3f}).")


def explain_view(r):
    st.pyplot(waterfall_figure(r), clear_figure=True, width=540)
    st.caption(f"Red bars push towards malignant, blue towards benign. Single XGBoost "
               f"p = {r['xgb_p']:.3f}. Missing: {', '.join(r['missing']) or 'none'}.")


def get_device():
    if "device" not in st.session_state:
        st.session_state["device"] = VirtualDevice()
        st.session_state["last_sent"] = None
    return st.session_state["device"]


@st.cache_resource(show_spinner=False)
def serial_device(port: str) -> SerialDevice:
    """One shared connection per COM port for the whole app. A second browser tab or a page refresh
    would otherwise try to open the same port again and get 'Access is denied'."""
    return SerialDevice(port)


def choose_device():
    """Virtual device (default) or the real ESP32 on a COM port. Returns (device, can_connect)."""
    dev = get_device()
    mode = st.radio("Device", ["Virtual device", "Real ESP32 (USB)"], horizontal=True,
                    key="dev_mode", label_visibility="collapsed")
    if mode == "Virtual device":
        if not isinstance(dev, VirtualDevice):
            dev.disconnect()
            dev = st.session_state["device"] = VirtualDevice()
            st.session_state["last_sent"] = None
        return dev, True
    ports = list_serial_ports()
    if not ports:
        st.warning("No COM port found. Plug in the ESP32 with a data USB cable and install the "
                   "USB driver (see hardware/README.md). This works only when the app runs on "
                   "the same PC as the ESP32, not on the online demo.")
        return dev, False
    labels = {p: f"{p}  {d}".strip() for p, d in ports}
    port = st.selectbox("COM port", list(labels), format_func=labels.get, key="dev_port")
    shared = serial_device(port)
    if dev is not shared:
        if isinstance(dev, SerialDevice):
            dev.disconnect()                       # leaving another port
        dev = st.session_state["device"] = shared
        st.session_state["last_sent"] = None
    return dev, True


def oled_svg(state, scale=3):
    """Draw the 128x64 OLED from the device state (blank if none)."""
    w, h = OLED_W * scale, OLED_H * scale
    parts = [f"<svg width='{w}' height='{h}' viewBox='0 0 {OLED_W} {OLED_H}' "
             f"xmlns='http://www.w3.org/2000/svg' style='background:#000;border:5px solid #1a1a2e;"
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
    glow = f"filter: drop-shadow(0 0 10px rgb({r},{g},{b}));" if state else ""
    return (f"<svg class='{'ledglow' if state else ''}' width='56' height='56' style='{glow}'><circle cx='28' cy='28' r='20' "
            f"fill='rgb({r},{g},{b})' stroke='#444' stroke-width='3'/></svg>")


DEVICE_VIEWS = ["Device board", "Result screen", "Test strip", "Gauge", "Serial & GPIO"]
VERDICT_COLOUR = {"POSITIVE": "#c62828", "NEGATIVE": "#2e7d32", "RECHECK": "#e69500"}
VERDICT_TEXT = {"POSITIVE": "High risk of malignancy. Refer for specialist assessment.",
                "NEGATIVE": "Low risk of malignancy. Routine care.",
                "RECHECK": "Model unsure. Further medical evaluation required."}


def bar_svg(state, w=230, h=26):
    lit = state.bar if state else 0
    cols = ["#2e7d32", "#43a047", "#7cb342", "#c0ca33", "#fdd835",
            "#ffb300", "#fb8c00", "#f4511e", "#e53935", "#c62828"]
    seg = (w - 9 * 3) / 10
    rects = "".join(
        f"<rect x='{i * (seg + 3):.1f}' y='0' width='{seg:.1f}' height='{h}' rx='3' "
        f"fill='{cols[i] if i < lit else '#2b2f36'}' "
        + (f'style="filter:drop-shadow(0 0 4px {cols[i]})"' if i < lit else "") + "/>"
        for i in range(10))
    return f"<svg width='{w}' height='{h}'>{rects}</svg>"


def board_html(state):
    buzz = state.buzzer if state else None
    verdict = state.verdict if state else "OFF"
    vcol = VERDICT_COLOUR.get(verdict, "#64748b")
    return f"""
<div class='pcb'>
  <div class='pcb-top'><span>ESP32 DevKit · virtual</span><span class='pwr {'on' if state else ''}'>● PWR</span></div>
  <div class='pcb-row'>
    <div>{oled_svg(state, scale=2)}<div class='pcb-lbl'>SSD1306 OLED 128×64 · I2C 0x3C</div></div>
    <div class='pcb-side'>
      <div class='pcb-item'>{led_svg(state)}<div class='pcb-lbl'>Red + green LED · GPIO 25/26</div></div>
      <div class='pcb-item'><div class='buzz {'on' if buzz else ''}'>{'♪ ' + buzz['pattern'] if buzz else '♪ silent'}</div>
        <div class='pcb-lbl'>Buzzer · GPIO 14</div></div>
      <div class='pcb-item'><div class='verdict-chip' style='background:{vcol}'>{verdict}</div>
        <div class='pcb-lbl'>Screen result</div></div>
    </div>
  </div>
  <div class='pcb-bar'>{bar_svg(state)}<div class='pcb-lbl'>LED bar: malignancy probability
    {f"{state.p * 100:.0f}%" if state else "—"} ({state.bar if state else 0}/10 lit)</div></div>
</div>"""


def result_screen_html(state):
    if state is None:
        return "<div class='bigscreen off'><div class='sym'>·</div><div class='v'>NO SIGNAL</div><div class='t'>Connect the device to show the result.</div></div>"
    col = VERDICT_COLOUR[state.verdict]
    return f"""
<div class='bigscreen' style='background:{col}'>
  <div class='sym'>{'−' if state.symbol == '-' else state.symbol}</div>
  <div class='v'>SCREEN {state.verdict}</div>
  <div class='t'>{VERDICT_TEXT[state.verdict]}</div>
  <div class='t2'>p = {state.p * 100:.1f}% · s = {state.s:.3f} · Not a diagnosis</div>
</div>"""


def strip_svg(state):
    """Lateral-flow style picture: C line always; T line strong = positive, faint = recheck."""
    t = {"POSITIVE": ("#b71c1c", 1.0), "RECHECK": ("#b71c1c", 0.28), "NEGATIVE": ("#b71c1c", 0.0)}
    tcol, top = t.get(state.verdict, ("#000", 0)) if state else ("#000", 0)
    ccol = "#b71c1c" if state else "#d1d5db"
    return f"""
<svg width='420' height='150' viewBox='0 0 420 150'>
  <rect x='5' y='40' width='410' height='70' rx='14' fill='#ffffff' stroke='#cbd5e1' stroke-width='2'/>
  <rect x='20' y='55' width='70' height='40' rx='8' fill='#e2e8f0'/>
  <text x='55' y='80' font-size='11' text-anchor='middle' fill='#64748b'>S</text>
  <rect x='150' y='52' width='170' height='46' rx='10' fill='#f8fafc' stroke='#94a3b8'/>
  <rect x='205' y='56' width='7' height='38' fill='{tcol}' opacity='{top}'/>
  <rect x='265' y='56' width='7' height='38' fill='{ccol}'/>
  <text x='208' y='118' font-size='13' text-anchor='middle' fill='#334155' font-weight='700'>T</text>
  <text x='268' y='118' font-size='13' text-anchor='middle' fill='#334155' font-weight='700'>C</text>
  <rect x='345' y='55' width='55' height='40' rx='6' fill='#0f4c81'/>
  <text x='372' y='80' font-size='10' text-anchor='middle' fill='#fff'>OVR</text>
</svg>"""


def gauge_svg(state):
    import math
    p = state.p if state else 0.0
    ang = math.pi * (1 - p)
    cx, cy, r = 160, 150, 120
    x, y = cx + (r - 18) * math.cos(ang), cy - (r - 18) * math.sin(ang)

    def arc(p0, p1, col):
        a0, a1 = math.pi * (1 - p0), math.pi * (1 - p1)
        x0, y0 = cx + r * math.cos(a0), cy - r * math.sin(a0)
        x1, y1 = cx + r * math.cos(a1), cy - r * math.sin(a1)
        return (f"<path d='M{x0:.1f},{y0:.1f} A{r},{r} 0 0 1 {x1:.1f},{y1:.1f}' stroke='{col}' "
                f"stroke-width='22' fill='none'/>")
    needle = (f"<g class='needle' style='--sweep:{-180 * p:.1f}deg'><line x1='{cx}' y1='{cy}' "
              f"x2='{x:.1f}' y2='{y:.1f}' stroke='#111827' stroke-width='4' stroke-linecap='round'/>"
              f"<circle cx='{cx}' cy='{cy}' r='8' fill='#111827'/></g>") if state else ""
    val = f"{p * 100:.1f}%" if state else "—"
    return f"""
<svg width='320' height='190' viewBox='0 0 320 190'>
  {arc(0, 0.5, '#2e7d32')}{arc(0.5, 1, '#c62828')}
  <text x='{cx - r}' y='{cy + 22}' font-size='11' text-anchor='middle' fill='#475569'>0%</text>
  <text x='{cx}' y='{cy - r - 16}' font-size='11' text-anchor='middle' fill='#475569'>50%</text>
  <text x='{cx + r}' y='{cy + 22}' font-size='11' text-anchor='middle' fill='#475569'>100%</text>
  <text x='{cx - 70}' y='{cy + 38}' font-size='11' text-anchor='middle' fill='#2e7d32' font-weight='700'>NEGATIVE</text>
  <text x='{cx + 70}' y='{cy + 38}' font-size='11' text-anchor='middle' fill='#c62828' font-weight='700'>POSITIVE</text>
  {needle}
  <text x='{cx}' y='{cy - 30}' font-size='22' text-anchor='middle' fill='#111827' font-weight='800'>{val}</text>
</svg>"""


# Sound design: one distinct tone per verdict so it can be told apart without looking.
# LOW = 1 short soft beep, HIGH = 3 long low alarm beeps, DEFER = 2 short beeps (pattern from
# src/device.py BUZZER, which is what the real buzzer on GPIO 14 will do).
TONE_HZ = {"LOW": 1760, "HIGH": 880, "DEFER": 1320}


def buzzer_wav(state) -> bytes:
    import io
    import wave
    rate = 22050
    if state is None:
        beeps, ms, f = 0, 0, 0
    else:
        beeps, ms = state.buzzer["beeps"], state.buzzer["ms"]
        f = TONE_HZ[state.label]
    n = int(rate * ms / 1000)
    t = np.arange(n) / rate
    env = np.minimum(1.0, np.minimum(np.arange(n), n - np.arange(n)) / (0.01 * rate))  # no clicks
    tone = (0.4 * env * np.sin(2 * np.pi * f * t) * 32767).astype(np.int16)
    gap = np.zeros(int(rate * 0.15), dtype=np.int16)
    sig = np.concatenate([np.concatenate([tone, gap]) for _ in range(beeps)] or [gap])
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(sig.tobytes())
    return buf.getvalue()


def device_panel(result, wide=False, run_id=None):
    cl, cr = st.columns([1, 1.45], gap='large') if wide else (st.container(),) * 2
    with cl:
        st.subheader("Device")
        dev, can_connect = choose_device()
        if (isinstance(dev, SerialDevice) and can_connect and not dev.connected
                and not st.session_state.get("no_auto")
                and st.session_state.get("auto_tried") != dev.port):
            st.session_state["auto_tried"] = dev.port       # try the real board once, by itself
            with st.spinner("Connecting to the ESP32 ..."):
                try:
                    dev.connect()
                except DeviceError as e:
                    st.error(f"Could not connect automatically: {e}")
            st.session_state["last_sent"] = None
        c1, c2, c3 = st.columns([1, 1, 1.6], vertical_alignment="center")
        if c1.button("Connect", disabled=dev.connected or not can_connect, width="stretch",
                     key="dev_connect"):
            st.session_state["no_auto"] = False
            try:
                dev.connect()
            except DeviceError as e:
                st.error(f"Could not connect: {e}")
            st.session_state["last_sent"] = None
        if c2.button("Disconnect", disabled=not dev.connected, width="stretch",
                     key="dev_disconnect"):
            dev.disconnect()
            st.session_state["no_auto"] = True
            st.session_state["last_sent"] = None
        new_msg = False
        if dev.connected and result is not None:
            msg = (result["device_label"], round(result["p"], 3), round(result["s"], 3))
            key = (run_id, msg) if run_id is not None else msg   # every Run click sends again
            if key != st.session_state["last_sent"]:
                try:
                    dev.send(*msg)
                    new_msg = True
                except DeviceError as e:
                    st.error(f"Device error: {e}")
                st.session_state["last_sent"] = key
        state = dev.read_state()
        sound_on = st.toggle("Buzzer sound", value=True, key="dev_sound",
                             help="Plays the buzzer pattern when the device receives a result: "
                                  "LOW 1 short beep, HIGH 3 long beeps, DEFER 2 short beeps.")
        if state and sound_on:
            # autoplay only on a freshly received result; the player below lets you replay it
            st.audio(buzzer_wav(state), format="audio/wav", autoplay=new_msg)
        c3.caption(("🟢 Connected · showing the STATE reply" if dev.connected
                    else "⚪ Disconnected · click Connect to send the result"))
        if dev.connected and result is None:
            st.caption("Connected. Click Run prediction above: the result goes to the board.")
        view = st.radio("Output view", DEVICE_VIEWS, horizontal=True, key="dev_view",
                        label_visibility="collapsed")
    with cr:
        if view == "Device board":
            st.markdown(board_html(state), unsafe_allow_html=True)
        elif view == "Result screen":
            st.markdown(result_screen_html(state), unsafe_allow_html=True)
        elif view == "Test strip":
            st.markdown(f"<div class='strip-wrap'>{strip_svg(state)}</div>", unsafe_allow_html=True)
            verdict = state.verdict if state else "—"
            st.markdown(f"<div class='strip-key'><b>Result: {verdict}</b> · C = control line "
                        f"(device working) · T = result line. Two lines = POSITIVE, only C = "
                        f"NEGATIVE, faint T = RECHECK.<br>A picture for easy reading only: the model "
                        f"gives a risk, not a test result. Not a diagnosis.</div>",
                        unsafe_allow_html=True)
        elif view == "Gauge":
            g1, g2 = st.columns([1.3, 1], vertical_alignment="center")
            g1.markdown(gauge_svg(state), unsafe_allow_html=True)
            if state:
                g2.markdown(f"<div class='verdict-chip big' style='background:"
                            f"{VERDICT_COLOUR[state.verdict]}'>SCREEN {state.verdict}</div>"
                            f"<div class='section-sub'>Needle = malignancy probability p. Right of "
                            f"50% = positive. Unsure cases (s &gt; s_max) show RECHECK.</div>",
                            unsafe_allow_html=True)
        else:
            if state:
                rows = [{"GPIO": pin, "part": f"LED {v['colour']}", "duty": v["duty"],
                         "level": v["level"], "avg V": v["volts"]} for pin, v in state.gpio.items()]
                rows.append({"GPIO": 14, "part": "Buzzer", "duty": state.buzzer["beeps"],
                             "level": state.buzzer["pattern"], "avg V": 0.0})
            else:
                rows = [{"GPIO": pin, "part": c, "duty": 0, "level": "LOW", "avg V": 0.0}
                        for pin, c in ((25, "LED R"), (26, "LED G"), (14, "Buzzer"))]
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height=178)
    with cl:
        lines = [f"{e.time} {e.direction}  {e.text}" for e in dev.log[-20:]]
        st.markdown("<div class='mini-title'>Serial log (TX app→device, RX device→app)</div>",
                    unsafe_allow_html=True)
        with st.container(height=78, border=False):
            st.code("\n".join(lines[::-1]) or "(empty)", language=None)
    st.session_state["device_state"] = state


def find_esp32_port():
    """COM port of a USB-serial ESP32 board (CP210x / CH340 ...), or None."""
    usb = ("CP210", "CH340", "CH910", "FTDI", "USB")
    for port, desc in list_serial_ports():
        if any(k in (desc or "").upper() for k in usb):
            return port
    return None


def analyse_device(result, run_id):
    """Step 3 of the Analyse page. No device choice: the real ESP32 connects by itself when a
    result is to be shown; with no board plugged in the on-screen board shows the same output."""
    port = find_esp32_port()
    if port:
        dev = serial_device(port)
    else:
        dev = st.session_state.setdefault("analyse_screen", VirtualDevice())
    if result is None:
        st.caption(f"Click Run prediction. Output goes to the ESP32 on {port}." if port else
                   "Click Run prediction. No ESP32 found here, so the result shows on the on-screen board.")
        return
    msg = (result["device_label"], round(result["p"], 3), round(result["s"], 3))
    key = (run_id, port, msg)                       # every Run click sends (and beeps) again
    new_msg = False
    if key != st.session_state.get("last_sent"):
        st.session_state["dev_error"] = None
        if not dev.connected:
            with st.spinner("Connecting to the ESP32 ..." if port else "Starting the on-screen board ..."):
                try:
                    dev.connect()
                except DeviceError as e:
                    st.session_state["dev_error"] = f"Could not connect to {port}: {e}"
        if dev.connected:
            try:
                dev.send(*msg)
                new_msg = True
            except DeviceError as e:
                st.session_state["dev_error"] = f"Device error: {e}"
        st.session_state["last_sent"] = key
    state = dev.read_state()
    cl, cr = st.columns([1, 1.45], gap="large")
    with cl:
        if st.session_state.get("dev_error"):
            st.error(st.session_state["dev_error"] + "  Close Arduino Serial Monitor and other "
                     "programs that use the port, then click Send again.")
        elif state:
            if port:
                st.success(f"Sent to the ESP32 on {port}. Screen: {state.verdict}.")
            else:
                st.info("No ESP32 on this computer's server, so this is the on-screen board. To use the real "
                        "board from this page, plug it into your PC and use the Connect ESP32 (USB) "
                        f"button below in Chrome or Edge. Screen: {state.verdict}.")
        if st.button("Send again to the board", key="dev_resend", width="stretch"):
            st.session_state["run_id"] = st.session_state.get("run_id", 0) + 1
            st.rerun()
        sound_on = st.toggle("Beep sound", value=True, key="dev_sound",
                             help="LOW 1 short beep, HIGH 3 long beeps, DEFER 2 short beeps.")
        if state and sound_on:
            st.audio(buzzer_wav(state), format="audio/wav", autoplay=new_msg)
        lines = [f"{e.time} {e.direction}  {e.text}" for e in dev.log[-20:]]
        with st.expander("Serial log (TX app to device, RX device to app)"):
            st.code("\n".join(lines[::-1]) or "(empty)", language=None)
    with cr:
        st.markdown(board_html(state), unsafe_allow_html=True)
    if not port:
        st.markdown("**Real ESP32 from this browser (USB, Chrome or Edge)**")
        st.html(message_html(*msg, run_id))
        components.html(web_serial_html(), height=130)
    st.session_state["device_state"] = state


def votes_svg(result, w=560):
    """Every model's own probability as a dot: 5 DNN networks and 25 XGBoost models."""
    rows = [("DNN", "5 networks", result["votes_dnn"]), ("XGBoost", "25 models", result["votes_xgb"])]
    x0, x1, h = 96, w - 16, 132

    def X(v):
        return x0 + (x1 - x0) * v
    parts = [f"<svg viewBox='0 0 {w} {h}' xmlns='http://www.w3.org/2000/svg'>",
             f"<rect x='{x0}' y='8' width='{X(.5) - x0}' height='{h - 38}' rx='8' fill='#e8f5e9'/>",
             f"<rect x='{X(.5)}' y='8' width='{x1 - X(.5)}' height='{h - 38}' rx='8' fill='#fdecea'/>",
             f"<line x1='{X(.5)}' y1='8' x2='{X(.5)}' y2='{h - 30}' stroke='#64748b' "
             f"stroke-dasharray='4 3'/>"]
    for r, (name, sub, votes) in enumerate(rows):
        cy = 40 + r * 44
        parts.append(f"<text x='8' y='{cy - 2}' font-size='12' font-weight='700' fill='#0f172a'>"
                     f"{name}</text><text x='8' y='{cy + 11}' font-size='10' fill='#64748b'>{sub}</text>")
        for i, v in enumerate(votes):
            jy = cy + ((i * 7) % 7 - 3) * 4.5
            col = "#c62828" if v >= .5 else "#2e7d32"
            parts.append(f"<circle class='vdot' style='animation-delay:{i * 25}ms' cx='{X(v):.1f}' "
                         f"cy='{jy}' r='4.5' fill='{col}' fill-opacity='.75' stroke='#fff'/>")
        m = float(np.mean(votes))
        parts.append(f"<rect x='{X(m) - 1.5:.1f}' y='{cy - 18}' width='3' height='36' rx='1.5' "
                     f"fill='#0f172a'><title>mean {m:.2f}</title></rect>")
    for t in (0, .25, .5, .75, 1):
        parts.append(f"<text x='{X(t)}' y='{h - 14}' font-size='10' text-anchor='middle' "
                     f"fill='#64748b'>{int(t * 100)}%</text>")
    parts.append(f"<text x='{(x0 + X(.5)) / 2}' y='{h - 2}' font-size='10' text-anchor='middle' "
                 f"fill='#2e7d32' font-weight='700'>leans benign</text><text x='{(X(.5) + x1) / 2}' "
                 f"y='{h - 2}' font-size='10' text-anchor='middle' fill='#c62828' "
                 f"font-weight='700'>leans malignant</text></svg>")
    return "".join(parts)


def ai_insights(result, vals, wide=True):
    """Votes of every model, plain-language summary, percentiles and similar training patients."""
    from src import insight
    if "votes_xgb" not in result or "votes_dnn" not in result:   # result made by an older version
        result = predict(vals)
    summary = insight.plain_summary(result, vals)
    ctx = insight.percentile_context(vals)
    near = insight.nearest_cases(vals)

    def votes():
        st.markdown("<div class='mini-title'>What each model says <span class='ai-tag'>ENSEMBLE "
                    "VOTES</span></div>", unsafe_allow_html=True)
        st.markdown(f"<div class='vote-card'>{votes_svg(result)}</div>", unsafe_allow_html=True)

    def words():
        st.markdown("<div class='mini-title'>In plain words <span class='ai-tag'>RULE-BASED, NOT "
                    "A CHATBOT</span></div>", unsafe_allow_html=True)
        st.markdown("<ul class='ai-list'>" + "".join(f"<li>{t}</li>" for t in summary[:-1])
                    + "</ul>", unsafe_allow_html=True)

    def where():
        st.markdown("<div class='mini-title'>Where this patient sits among 279 training patients"
                    "</div>", unsafe_allow_html=True)
        rows = "".join(
            f"<div class='pct-row'><span class='nm'>{c['feature']}</span><div class='tr'>"
            f"<i style='left:{c['percentile']:.0f}%'></i></div><span class='vl'>"
            f"{c['value']:,.1f}</span></div>" for c in ctx)
        st.markdown(f"<div class='vote-card'>{rows or 'No key values entered.'}</div>",
                    unsafe_allow_html=True)

    def similar():
        st.markdown(f"<div class='mini-title'>Most similar training patients <span class='ai-tag'>"
                    f"{near['n_malignant']} OF {near['k']} MALIGNANT</span></div>",
                    unsafe_allow_html=True)
        body = "".join(
            f"<tr><td>#{c['subject_id']}</td><td>{c['recorded'].title()}</td>"
            f"<td>{'-' if c['HE4'] is None else f'{c['HE4']:,.0f}'}</td>"
            f"<td>{'-' if c['CA125'] is None else f'{c['CA125']:,.0f}'}</td>"
            f"<td>{'-' if c['Age'] is None else f'{c['Age']:.0f}'}</td></tr>"
            for c in near["cases"])
        st.markdown(f"<div class='vote-card'><table class='near'><tr><th>ID</th><th>Recorded</th>"
                    f"<th>HE4</th><th>CA125</th><th>Age</th></tr>{body}</table></div>",
                    unsafe_allow_html=True)

    if wide:
        a, b = st.columns([1.15, 1], gap="large")
        with a:
            votes()
            words()
        with b:
            where()
            similar()
    else:
        with st.container(height=440, border=False):
            votes()
            words()
            where()
            similar()
    st.caption("Built only from the trained models and the 279 development patients (never the "
               "hold-out set). " + C.DISCLAIMER)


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
            f"Malignancy probability (main DNN, p):    {result['p'] * 100:.1f}%",
            f"XGBoost ensemble mean probability:        {result['p_ens'] * 100:.1f}%",
            f"Model disagreement (ensemble SD s):       {result['s']:.3f}",
            f"Thresholds: tau {result['tau']:.2f}, s_max {result['s_max']:.3f}",
            f"Single XGBoost probability:               {result['xgb_p'] * 100:.1f}%",
            f"Missing features: {', '.join(result['missing']) or 'none'}", "",
            f"FINAL RESULT: {result['decision'].upper()}",
            f"SCREEN RESULT: {VERDICT[result['device_label']]} (positive = high risk, needs "
            f"specialist follow-up; not a diagnosis)"]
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
    fig, ax = plt.subplots(figsize=(3.4, 2.9))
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
    fig, ax = plt.subplots(figsize=(7.5, 3.5))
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
    try:
        preds, t3, t2, ens, rc = holdout_tables()
    except FileNotFoundError:
        st.warning("Results not found. Run `python run_all.py` first.")
        return
    from sklearn.metrics import roc_auc_score
    ye, pe = ens["y"].to_numpy(), ens["p"].to_numpy()
    acc = ((pe >= 0.5) == ye).mean()
    sens = ((pe >= 0.5) & (ye == 1)).sum() / (ye == 1).sum()
    spec = ((pe < 0.5) & (ye == 0)).sum() / (ye == 0).sum()
    n_def = int((ens["decision"] == DEFER).sum())
    k = st.columns(5)
    kpi(k[0], "Accuracy", f"{acc * 100:.1f}%")
    kpi(k[1], "ROC-AUC", f"{roc_auc_score(ye, pe):.3f}")
    kpi(k[2], "Sensitivity", f"{sens * 100:.1f}%", "high")
    kpi(k[3], "Specificity", f"{spec * 100:.1f}%", "low")
    kpi(k[4], "Referred (unsure)", f"{n_def} / 70", "defer")
    st.caption("Ensemble on the 70 hold-out patients, threshold 0.5. Real data: Lu et al. "
               "public dataset, 349 patients; models trained on 279. No synthetic data.")
    tab_cm, tab_acc, tab_roc = st.tabs(["Confusion matrix", "Accuracy by model",
                                        "ROC & risk-coverage"])
    with tab_cm:
        choice = st.radio("Model", ["Ensemble (used for the decision)", "XGBoost", "RF", "SVM",
                                    "DNN"], horizontal=True, key="perf_model",
                          label_visibility="collapsed")
        if choice.startswith("Ensemble"):
            y, p = ens["y"].to_numpy(), ens["p"].to_numpy()
        else:
            y, p = preds["y"].to_numpy(), preds[choice].to_numpy()
        pred = (p >= 0.5).astype(int)
        from sklearn.metrics import confusion_matrix
        cm = confusion_matrix(y, pred, labels=[0, 1])
        c1, c2 = st.columns([1, 1.25], gap="large")
        with c1:
            st.pyplot(confusion_figure(cm, f"{choice.split(' (')[0]}, hold-out n = 70"),
                      clear_figure=True, width=330)
        with c2:
            st.markdown("<div class='mini-title'>Classification report</div>",
                        unsafe_allow_html=True)
            st.dataframe(class_report(y, pred), hide_index=True, width="stretch")
            tn, fp, fn, tp = cm.ravel()
            st.caption(f"TP {tp}, FN {fn}, FP {fp}, TN {tn}. Malignant = positive.")
            if choice.startswith("Ensemble"):
                n_def = int((ens["decision"] == DEFER).sum())
                st.info(f"With the uncertainty rule, {n_def} of 70 patients get "
                        f"'Further Medical Evaluation Required' instead of a label.")
    with tab_acc:
        st.pyplot(accuracy_figure(t2, t3), clear_figure=True, width=760)
    with tab_roc:
        r1, r2 = st.columns([1, 1.1], gap="large")
        with r1:
            roc = C.FIGURES_DIR / "fig2_roc.png"
            if roc.exists():
                st.image(str(roc), width=360)
        with r2:
            st.markdown("<div class='mini-title'>Risk-coverage (ensemble, hold-out)</div>",
                        unsafe_allow_html=True)
            show = rc[["tau", "retained", "deferred", "accuracy_retained"]].rename(
                columns={"accuracy_retained": "accuracy on kept"}).round(3)
            st.dataframe(show, hide_index=True, width="stretch")
            st.caption("Higher tau defers more patients and makes fewer mistakes on the rest.")


def prediction_tab():
    samples = holdout_samples()
    t1, t2 = st.columns([1.2, 2.3], vertical_alignment="bottom")
    source = t1.radio("Input", ["Hold-out sample patient", "Upload one-row CSV"],
                      horizontal=True, key="quick_source", label_visibility="collapsed")
    base, key, recorded, name = {}, "none", None, "Uploaded patient"
    if source == "Hold-out sample patient":
        labels = [f"SUBJECT_ID {i} (recorded {r})" for i, r in
                  zip(samples[C.ID_COL], samples["recorded"])]
        qp = st.query_params.get("patient")      # optional ?patient=<SUBJECT_ID> link
        ids = [str(i) for i in samples[C.ID_COL]]
        start = ids.index(qp) if qp in ids else 0
        pick = t2.selectbox("Hold-out patient (never used for training)", labels, index=start,
                            key="holdout_pick", label_visibility="collapsed")
        row = samples.iloc[labels.index(pick)]
        base = row[features()].to_dict()
        key, recorded = f"s{row[C.ID_COL]}", row["recorded"]
        name = f"hold-out SUBJECT_ID {row[C.ID_COL]}"
    else:
        up = t2.file_uploader("CSV with one patient row and feature columns", type="csv",
                              label_visibility="collapsed")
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

    left, right = st.columns([1.05, 1], gap="large")
    with left:
        with st.container(border=True):
            vals = patient_inputs(base, key)
            if recorded:
                st.caption(f"Recorded label for this hold-out patient: {recorded}. "
                           f"Edit any value to see the result change.")
    result = predict(vals)
    st.session_state["last_result"] = result
    report = patient_report(result, vals, recorded, name)
    st.session_state["last_report"] = report
    with right:
        tr, ti, te, td, tp = st.tabs(["Result", "AI insights", "Why (SHAP)", "Virtual device",
                                      "Report"])
        with tr:
            show_result(result)
        with ti:
            ai_insights(result, vals, wide=False)
        with te:
            explain_view(result)
        with td:
            device_panel(result)
        with tp:
            with st.container(height=280, border=False):
                st.text(report)
            st.download_button("Download report (Word document)", report_to_docx(report),
                               file_name="ovarian_risk_report.docx", mime=DOCX_MIME)
    return result


def _app_password():
    pw = os.environ.get("APP_PASSWORD")
    if pw:
        return pw
    try:
        return st.secrets.get("APP_PASSWORD")
    except Exception:  # no secrets file
        return None


def get_store():
    """Not cached on purpose: a cached store survives code reloads with stale methods."""
    from src import patients as _P
    return PatientStore(os.environ.get("OVARIAN_PATIENT_DIR") or _P.PATIENT_DIR)


def _date(stamp: str, fmt="%d %b %Y") -> str:
    try:
        return pd.Timestamp(stamp).strftime(fmt) if stamp else ""
    except (ValueError, TypeError):
        return ""


def _initials(name: str) -> str:
    import re
    words = re.findall(r"[A-Za-z]+", name)
    if len(words) >= 2:
        return (words[0][0] + words[1][0]).upper()
    return (words[0][:2] if words else (name.strip()[:2] or "?")).upper()


def risk_chip(decision: str) -> str:
    if not decision or (isinstance(decision, float) and np.isnan(decision)):
        return "<span class='chip chip-none'>No result yet</span>"
    cls = {HIGH: "chip-high", LOW: "chip-low"}.get(decision, "chip-defer")
    text = {HIGH: "High risk", LOW: "Low risk"}.get(decision, "Further evaluation")
    return f"<span class='chip {cls}'>{text}</span>"


def _open(pid):
    if pid:
        st.query_params["pid"] = pid
    elif "pid" in st.query_params:
        del st.query_params["pid"]
    st.session_state.pop("pt_table", None)


def _unlocked() -> bool:
    pw = _app_password()
    if not pw or st.session_state.get("patients_unlocked"):
        return True
    with st.container(border=True):
        st.markdown("#### Patient records are locked")
        entered = st.text_input("Password", type="password", key="pw_in")
        if entered and entered == pw:
            st.session_state["patients_unlocked"] = True
            st.rerun()
        elif entered:
            st.error("Wrong password.")
    return False


@st.dialog("New patient")
def new_patient_dialog():
    store = get_store()
    with st.form("new_patient", clear_on_submit=True, border=False):
        name = st.text_input("Patient name or code", key="np_name", placeholder="e.g. PT-017")
        c1, c2 = st.columns(2)
        dob = c1.date_input("Date of birth (optional)", value=None,
                            min_value=date(1900, 1, 1), max_value=date.today(),
                            format="DD/MM/YYYY", key="np_dob")
        notes = st.text_area("Notes (optional)", key="np_notes", height=80)
        st.caption("Use a code, not a real name, on the online demo.")
        if st.form_submit_button("Create patient", type="primary", width="stretch"):
            try:
                pid = store.create_patient(name, None, notes, birth_date=dob.isoformat() if dob else None)
                st.session_state["pt_msg"] = f"Created {pid}: {name.strip()}"
                _open(pid)
                st.rerun()
            except PatientError as e:
                st.error(str(e))


def page_patients():
    page_header("Patients", "Every patient has a separate space for uploaded test files, "
                            "records and prediction history.")
    if not _unlocked():
        return
    store = get_store()
    ids = {p["id"] for p in store.list_patients()}
    pid = st.query_params.get("pid")
    if pid in ids:
        patient_page(store, features(), pid)
        return
    if pid:
        _open(None)
    patients_list(store, features())


def patients_list(store, feats):
    patients = store.list_patients()
    if patients:
        n_rec = sum(p.get("records", 0) for p in patients)
        n_high = sum(p.get("last_result") == HIGH for p in patients)
        n_defer = sum(p.get("last_result") == DEFER for p in patients)
        k = st.columns(4)
        kpi(k[0], "Patients", len(patients))
        kpi(k[1], "Test records", n_rec)
        kpi(k[2], "Latest: high risk", n_high, "high")
        kpi(k[3], "Latest: further evaluation", n_defer, "defer")

    f1, f2, f3, f5 = st.columns([3, 1.3, 1.3, 1.2], vertical_alignment="bottom")
    q, day, order = "", "All dates", "Newest first"
    if patients:
        q = f1.text_input("Search", key="pt_search", placeholder="🔍  Search by name, code or ID",
                          label_visibility="collapsed").strip().lower()
        days = sorted({_date(p.get("created", ""), "%Y-%m-%d") for p in patients}, reverse=True)
        day = f2.selectbox("Date", ["All dates"] + days, key="pt_day",
                           format_func=lambda d: d if d == "All dates" else _date(d),
                           label_visibility="collapsed")
        order = f3.selectbox("Sort", ["Newest first", "Oldest first", "Name A-Z",
                                      "Last activity"], key="pt_sort",
                             label_visibility="collapsed")
    if f5.button("＋  New patient", type="primary", width="stretch", key="new_patient_btn"):
        new_patient_dialog()

    if not patients:
        st.markdown("<div class='empty'><b>No patients yet</b><br>Click <b>＋ New patient</b> to "
                    "create the first one, then upload a CSV or Excel file of test results."
                    "</div>", unsafe_allow_html=True)
        if st.button("Load 4 sample patients (real rows of the public dataset, demo)",
                     key="load_samples", width="stretch"):
            load_sample_patients(store, feats)
            st.rerun()
        return
    if st.session_state.get("pt_sig") != (q, day, order):
        st.session_state["pt_sig"] = (q, day, order)
        st.session_state["pt_page"] = 1
    if q:
        patients = [p for p in patients if q in p["name"].lower() or q in p["id"].lower()]
    if day != "All dates":
        patients = [p for p in patients if _date(p.get("created", ""), "%Y-%m-%d") == day]
    if order == "Name A-Z":
        patients.sort(key=lambda p: p["name"].lower())
    elif order == "Last activity":
        patients.sort(key=lambda p: p.get("last_activity", ""), reverse=True)
    else:
        patients.sort(key=lambda p: (p.get("created", ""), p["id"]), reverse=order == "Newest first")
    if not patients:
        st.info("No patient matches this search.")
        return

    st.markdown("<div class='prow phead'><span>Patient</span><span>Created</span>"
                "<span>Records</span><span>Last upload</span><span>Latest result</span>"
                "<span class='go'>Action</span></div>", unsafe_allow_html=True)

    def row(p):
        with st.container(key=f"ptrow_{p['id']}"):
            st.markdown(f"""
<div class='prow'>
  <span class='pcell'><span class='avatar sm'>{_html.escape(_initials(p['name']))}</span>
    <span><b>{_html.escape(p['name'])}</b><br><span class='pid'>{_html.escape(p['id'])}</span></span></span>
  <span>{_date(p.get('created', ''), '%d %b %Y, %H:%M')}</span>
  <span>{p.get('records', 0)}</span>
  <span>{_date(p.get('last_upload', ''), '%d %b %Y, %H:%M') or '—'}</span>
  <span>{risk_chip(p.get('last_result', ''))}</span>
  <span class='go'>Open →</span>
</div>""", unsafe_allow_html=True)
            if st.button(f"Open {p['name']}", key=f"open_{p['id']}"):
                _open(p["id"])
                st.rerun()

    pages = max(1, -(-len(patients) // PAGE_SIZE))
    page = min(max(st.session_state.get("pt_page", 1), 1), pages)
    st.session_state["pt_page"] = page
    total = len(patients)
    first = (page - 1) * PAGE_SIZE
    patients = patients[first:first + PAGE_SIZE]
    if order in ("Newest first", "Oldest first"):
        groups = {}
        for p in patients:
            groups.setdefault(_date(p.get("created", "")) or "Unknown date", []).append(p)
        for day, ps in groups.items():
            st.markdown(f"<div class='day'>{day} <span>{len(ps)} patient"
                        f"{'s' if len(ps) > 1 else ''}</span></div>", unsafe_allow_html=True)
            for p in ps:
                row(p)
    else:
        for p in patients:
            row(p)
    if pages > 1:
        c0, c1, c2, c3 = st.columns([7, .8, 1, .8], vertical_alignment="center")
        c0.caption(f"Showing {first + 1}–{first + len(patients)} of {total} patients")
        if c1.button("‹ Prev", key="pt_prev", disabled=page == 1, width="stretch"):
            st.session_state["pt_page"] = page - 1
            st.rerun()
        c2.markdown(f"<div class='pager'>Page {page} of {pages}</div>", unsafe_allow_html=True)
        if c3.button("Next ›", key="pt_next", disabled=page == pages, width="stretch"):
            st.session_state["pt_page"] = page + 1
            st.rerun()


from contextlib import contextmanager  # noqa: E402


@contextmanager
def guard(what):
    """Keep one broken panel from taking the whole page down; say what failed."""
    try:
        yield
    except Exception as e:  # noqa: BLE001 - Streamlit's own stop/rerun signals are re-raised
        if type(e).__module__.startswith("streamlit"):
            raise
        st.error(f"{what} could not be shown ({type(e).__name__}: {e}). Run the prediction "
                 f"again; if it keeps failing, tell the developer.")


def _file_rank(i: int) -> str:
    """0 -> Latest, 1 -> Previous, 2 -> 2nd previous, 3 -> 3rd previous, ..."""
    if i == 0:
        return "Latest"
    if i == 1:
        return "Previous"
    suffix = "th" if 10 <= i % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(i % 10, "th")
    return f"{i}{suffix} previous"


def previous_reports(store, pid, prof, recs, hist, feats):
    """Every saved prediction of this patient, newest first, with its report to read or download.

    Reports saved when the prediction ran are shown as they were. Predictions made before reports
    were kept are rebuilt from the stored record with the current models (and labelled so).
    """
    if hist.empty:
        st.info("No reports yet. Each time you run a prediction, its report is saved here, so the "
                "result of an earlier file is still available after you upload a new one.")
        return
    saved = store.reports(pid)
    items = []
    for i, row in hist.iloc[::-1].reset_index(drop=True).iterrows():
        stamp = str(row["predicted_at"]).replace(":", "").replace("-", "").replace(" ", "-")
        name = next((n for n in saved if n == f"{row['record_id']}_{stamp}.txt"), None)
        items.append((row, name))
    labels = [f"{len(items) - i}.  {r['record_id']}  ·  {_date(r['predicted_at'], '%d %b %Y, %H:%M')}  ·  "
              f"{r['decision']}  ·  p {r['p'] * 100:.1f}%" for i, (r, _) in enumerate(items)]
    c1, c2 = st.columns([1.3, 1], gap="large")
    with c1:
        choice = st.selectbox("Report", labels, key=f"prev_{pid}_{len(items)}", label_visibility="collapsed")
        pick = labels.index(choice) if choice in labels else 0
        row, name = items[pick]
        if name:
            text, note = store.report_text(pid, name), "Report saved when the prediction ran."
        else:
            try:
                rec = store.record(pid, row["record_id"])
                vals = {f: (np.nan if pd.isna(rec.get(f)) else float(rec.get(f))) for f in feats}
                text = patient_report(predict(vals), vals, None,
                                      f"{pid} {prof['name']}, record {row['record_id']}")
                note = ("Rebuilt from the stored record with the current models (this prediction "
                        "was made before reports were saved).")
            except Exception as e:  # noqa: BLE001 - show, do not crash the page
                text, note = "", f"Could not rebuild this report: {e}"
        st.caption(note)
        if text:
            st.download_button("Download this report (Word document)", report_to_docx(text),
                               file_name=f"{pid}_{row['record_id']}_report.docx",
                               mime=DOCX_MIME, key=f"prevdl_{pid}_{pick}")
    with c2:
        if text:
            with st.container(height=330, border=False):
                st.text(text)


def patient_page(store, feats, pid):
    prof = store.profile(pid)
    recs, hist = store.records(pid), store.predictions(pid)
    # Up to 30 files are kept per patient (oldest dropped after that). `files` is newest first.
    cur = recs
    cur_ids = set(cur["record_id"])
    files = list(dict.fromkeys(recs["source_file"]))[::-1] if len(recs) else []   # newest first
    last = hist["decision"].iloc[-1] if len(hist) else ""
    if st.button("←  All patients", key="back_to_list"):
        _open(None)
        st.rerun()
    msg = st.session_state.pop("pt_msg", None)
    if msg:
        st.success(msg)
    meta = [f"Created {_date(prof['created'], '%d %b %Y, %H:%M')}"]
    if prof.get("birth_date"):
        meta.append(f"Born {_date(prof['birth_date'])}")
    elif prof.get("birth_year"):
        meta.append(f"Born {prof['birth_year']}")
    st.markdown(f"""
<div class='card profile'>
  <div class='avatar'>{_html.escape(_initials(prof['name']))}</div>
  <div class='who'><div class='pname'>{_html.escape(prof['name'])}</div>
    <div class='pmeta'><span class='pid'>{prof['id']}</span> · {' · '.join(meta)}</div>
    {f"<div class='pnotes'>{_html.escape(prof['notes'])}</div>" if prof.get('notes') else ''}</div>
  <div class='pstat'><span>Records</span><b>{len(cur)}</b></div>
  <div class='pstat'><span>Predictions</span><b>{len(hist)}</b></div>
  <div class='pstat'><span>Latest p</span><b>{f"{hist['p'].iloc[-1] * 100:.1f}%" if len(hist) else "—"}</b></div>
  <div class='latest'><div class='lbl'>Latest result</div>{risk_chip(last)}</div>
</div>""", unsafe_allow_html=True)

    t_an, t_ai, t_prev, t_rec, t_hist = st.tabs(
        ["Analyse", "AI insights", "Previous reports", "Records", "History"])
    msg = st.session_state.pop("upload_msg", None)
    with t_ai, guard("AI insights"):
        pr1 = st.session_state.get("patient_result")
        if pr1 and pr1[0] == pid and pr1[1] in cur_ids:
            ai_insights(pr1[2], pr1[3])
        else:
            st.info("Run a prediction in the Analyse tab first; the AI insights then appear here.")
    def upload_section():
        if msg:
            st.success(msg[0])
            for w in msg[1]:
                st.warning(w)
        st.markdown("<div class='section-sub'>Upload a CSV or Excel file: one row per test. "
                    "Every file is kept (up to 30 per patient; after that the oldest is "
                    "dropped). Run any of them below.</div>", unsafe_allow_html=True)
        gen = st.session_state.setdefault(f"upgen_{pid}", 0)
        up = st.file_uploader("Raw data file", type=["csv", "xlsx"], key=f"up_{pid}_{gen}",
                              label_visibility="collapsed")
        if up is not None:
            try:
                new_ids, warns = store.add_upload(pid, up.name, up.getvalue(), feats)
                st.session_state[f"upgen_{pid}"] = gen + 1          # empties the upload box
                st.session_state["upload_msg"] = (
                    f"Saved {up.name}: {len(new_ids)} record(s). It is the latest file; open the "
                    f"Click Run prediction below.", warns)
                st.session_state.pop("patient_result", None)
                st.rerun()
            except PatientError as e:
                st.error(str(e))
        st.markdown(f"<div class='mini-title'>Stored files ({len(files)} of {MAX_FILES})</div>",
                    unsafe_allow_html=True)
        if files:
            with st.container(height=170, border=False):
                for i, stored in enumerate(files):
                    shown = stored.split("_", 1)[1] if "_" in stored else stored
                    sub = recs[recs["source_file"] == stored]
                    try:
                        data = store.upload_bytes(pid, stored)
                    except PatientError:
                        data = None
                    fc1, fc2 = st.columns([5, 1.3], vertical_alignment="center")
                    fc1.markdown(
                        f"<div class='filecard'><span class='fic'>"
                        f"{_html.escape(shown.rsplit('.', 1)[-1].upper()[:4])}</span><span><b>"
                        f"{_html.escape(shown)}</b>{'<span class=latest-tag>LATEST</span>' if i == 0 else ''}"
                        f"<br><span class='fmeta'>{_file_rank(i)} · Uploaded "
                        f"{_date(sub['uploaded_at'].iloc[-1], '%d %b %Y, %H:%M')} · {len(sub)} "
                        f"record(s)</span></span></div>", unsafe_allow_html=True)
                    if data:
                        fc2.download_button("Download", data, file_name=shown,
                                            key=f"file_{pid}_{i}", width="stretch")
        else:
            st.markdown("<div class='empty'>No file uploaded yet.</div>", unsafe_allow_html=True)
    with t_prev, guard("Previous reports"):
        previous_reports(store, pid, prof, recs, hist, feats)
    with t_rec:
        if cur.empty:
            st.info("No records yet. Upload a file in the Analyse tab.")
        else:
            show = cur[["record_id", "uploaded_at", "source_file"] + KEY_FEATURES].copy()
            show["missing values"] = cur[feats].isna().sum(axis=1)
            st.dataframe(show, hide_index=True, width="stretch", height=300)
    with t_hist:
        if hist.empty:
            st.info("No predictions yet.")
        else:
            h = hist.iloc[::-1].copy()
            h["p"] = (h["p"] * 100).round(1).astype(str) + "%"
            st.dataframe(h.rename(columns={"p": "malignancy p", "s": "disagreement s"}),
                         hide_index=True, width="stretch", height=300)
    with t_an:
        st.markdown("<div class='mini-title'>Step 1 · Upload the test file (CSV or Excel)</div>",
                    unsafe_allow_html=True)
        upload_section()
        st.divider()
        st.markdown("<div class='mini-title'>Step 2 · Run the prediction and read the result</div>",
                    unsafe_allow_html=True)
        if cur.empty:
            st.info("This patient has no test records yet. Upload a file above.")
            return
        al, ar = st.columns([1, 1.05], gap="large")
        with al:
            with st.container(key=f"step2_{pid}"):
                chosen = files[0]                                     # the file just uploaded
                with st.expander("Run an older file instead (optional)"):
                    labels = [f"{_file_rank(i)}  ·  {f.split('_', 1)[-1]}  ·  "
                              f"{_date(recs[recs['source_file'] == f]['uploaded_at'].iloc[-1], '%d %b %Y, %H:%M')}"
                              for i, f in enumerate(files)]
                    pick = st.selectbox("Stored file", labels, key=f"file_pick_{pid}_{len(files)}",
                                        label_visibility="collapsed")
                    chosen = files[labels.index(pick)]
                in_file = recs[recs["source_file"] == chosen]["record_id"].tolist()
                rid = in_file[-1]
                c1, c2 = st.columns([2.2, 1], vertical_alignment="bottom")
                if len(in_file) > 1:
                    rid = c1.selectbox("Row in this file", in_file, index=len(in_file) - 1,
                                       key=f"rec_{pid}_{chosen}")
                else:
                    c1.caption(f"File: {chosen.split('_', 1)[-1]} · record {rid}")
                if c2.button("Run prediction", type="primary", key=f"run_{pid}", width="stretch"):
                    row = store.record(pid, rid)
                    vals = {f: (np.nan if pd.isna(row.get(f)) else float(row.get(f))) for f in feats}
                    res = predict(vals)
                    st.session_state["run_id"] = st.session_state.get("run_id", 0) + 1   # beep every run
                    store.save_prediction(pid, rid, res)
                    store.save_report(pid, rid, patient_report(
                        res, vals, None, f"{pid} {prof['name']}, record {rid}"))
                    st.session_state["patient_result"] = (pid, rid, res, vals)
                    st.rerun()
                pr = st.session_state.get("patient_result")
                if pr and pr[0] == pid and pr[1] in cur_ids:
                    _, prid, res, vals = pr
                    show_result(res)
                    rep = patient_report(res, vals, None, f"{pid} {prof['name']}, record {prid}")
                    st.download_button(f"Download report for {prid} (Word document)", report_to_docx(rep),
                                       file_name=f"{pid}_{prid}_report.docx", mime=DOCX_MIME,
                                       key=f"rep_{pid}_{prid}")
                else:
                    st.caption("Click Run prediction. The result is shown, sent to the board and the buzzer "
                               "beeps. Each run is saved to History.")
        with ar:
            if pr and pr[0] == pid and pr[1] in cur_ids:
                explain_view(pr[2])
            else:
                st.markdown("<div class='empty'>The explanation chart appears here after a "
                            "prediction.</div>", unsafe_allow_html=True)
        st.divider()
        st.markdown("<div class='mini-title'>Step 3 · Result on the device and beep</div>"
                    "<div class='section-sub'>After Run prediction the ESP32 connects by itself, shows "
                    "the result (screen, LED) and beeps by risk. Close Arduino Serial Monitor first. "
                    "Research prototype. Not a medical diagnosis.</div>", unsafe_allow_html=True)
        cur_pr = st.session_state.get("patient_result")
        analyse_device(cur_pr[2] if cur_pr and cur_pr[0] == pid and cur_pr[1] in cur_ids else None,
                       st.session_state.get("run_id"))


def page_quick():
    page_header("Quick check", "Try the model on a real hold-out patient or a one-row CSV, "
                               "and see the result on the virtual ESP32 display.")
    return prediction_tab()


def page_scan():
    from src import scan
    page_header("Scan upload", "Upload a CT or ultrasound image. Checked here; predicted only if "
                               "a validated scan model exists.")
    c1, c2 = st.columns([1, 1], gap="large")
    with c1:
        up = st.file_uploader("Scan image (JPG or PNG, one cropped scan)",
                              type=["jpg", "jpeg", "png"], key="scan_up")
        scan_res = scan.analyse_scan(up.getvalue()) if up is not None else None
        if scan_res is not None and scan_res.ok:
            st.image(up.getvalue(), caption=up.name, width=300)
    with c2:
        if up is None:
            st.markdown("<div class='card'><h4>How this works</h4><p>The blood-marker model in "
                        "this project was trained on tables of lab values, never on images. "
                        "A scan needs its own model trained on labelled benign/malignant scans.</p>"
                        "<p>Until such a model is installed, this page checks the file and "
                        "<b>shows no prediction</b>, because any number would be invented.</p>"
                        "</div>", unsafe_allow_html=True)
        else:
            r = scan_res
            if not r.ok:
                st.error(r.message)
            else:
                st.markdown(f"<div class='card'><h4>Image check</h4><p>{r.width} x {r.height} "
                            f"px · {'grey scan' if r.grayscale_like else 'coloured image'}</p>"
                            f"</div>", unsafe_allow_html=True)
                for w in r.warnings:
                    st.warning(w)
                if r.p is None:
                    st.info(r.message)
                else:
                    st.metric("Scan model: malignancy probability", f"{r.p:.3f}")
                    st.caption(r.message)
    st.caption(C.DISCLAIMER)


def page_performance():
    page_header("Model performance", "Real results on 70 hold-out patients the models never "
                                     "saw during training.")
    performance_tab()


def page_about():
    page_header("About this project", "What it does, how it works, and its limits.")
    st.markdown("""
<div class='pipe'>
<div class='node'><div class='n'>1</div><b>Blood tests</b><span>48 routine values: HE4, CA125, CEA,
age and more. Blank = not measured.</span></div>
<div class='node'><div class='n'>2</div><b>Deep neural network</b><span>5 networks give the main
probability p of malignancy.</span></div>
<div class='node'><div class='n'>3</div><b>25-model check</b><span>XGBoost models vote; their spread
s shows how sure the answer is.</span></div>
<div class='node'><div class='n'>4</div><b>Safety rule</b><span>Unsure or conflicting cases are
sent for further evaluation.</span></div>
<div class='node'><div class='n'>5</div><b>Result + device</b><span>High / Low / Recheck on screen
and the ESP32 display.</span></div>
</div>""", unsafe_allow_html=True)
    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        st.markdown("""
<div class='card'>
<h4>What it does</h4>
<p>Estimates whether an ovarian tumour is more likely <b>benign</b> or <b>malignant</b> from
routine blood tests and tumour markers (HE4, CA125, CEA, AFP, blood counts, liver and kidney
results, age, menopause).</p>
<h4>How it works</h4>
<ol>
<li>The <b>main model is a deep neural network (DNN)</b>, trained on 279 real patients.
<b>p</b> = its malignancy probability.</li>
<li>25 XGBoost models (the paper's uncertainty method) give <b>s</b> = how much they disagree.</li>
<li>If they are unsure, disagree with each other, or disagree with the DNN, the app says
<b>Further evaluation</b> instead of guessing. Otherwise it reports <b>High risk</b> or
<b>Low risk</b> from the DNN.</li>
<li>SHAP shows which test values pushed the result up or down.</li>
</ol>
<h4>Data</h4>
<p>Lu et al. public dataset: 349 patients (171 malignant, 178 benign) from one hospital.
70 patients were kept aside and used only once for the final test.</p>
</div>""", unsafe_allow_html=True)
    with c2:
        st.markdown("""
<div class='card'>
<h4>Limits</h4>
<ul>
<li>Research prototype. Not a medical diagnosis.</li>
<li>Data from a single hospital; not tested on other hospitals yet.</li>
<li>Online demo storage is temporary and not secured for real patient data.</li>
<li>The ESP32 only displays the result; it does not detect anything.</li>
</ul>
</div>""", unsafe_allow_html=True)


CSS = """
<style>
:root { --brand:#0f4c81; --ink:#1f2937; --muted:#6b7280; --line:#e5e7eb; --bg:#f5f7fb; }
.block-container { padding: 1rem 2rem 1rem; max-width: 1500px; }
html { font-size: 14px; }
[data-testid="stSidebar"][data-collapsed="false"] { min-width: 210px !important;
  max-width: 210px !important; }
[data-testid="stSidebarContent"] { padding-top: .4rem; }
[data-testid="stVerticalBlock"] { gap: .75rem; }
.block-container [data-testid="stMarkdownContainer"] { margin-bottom: 0 !important; }
[data-testid="stMarkdownContainer"] p { margin-bottom: .2rem; }
.stApp:has([data-testid="stSidebar"][data-collapsed="true"]) .block-container {
  padding-top: 3.4rem; }
.stTextInput input, .stNumberInput input, [data-baseweb="select"] > div {
  min-height: 2.1rem; padding-top: .2rem; padding-bottom: .2rem; font-size: .92rem; }
[data-testid="stWidgetLabel"] p { font-size: .8rem !important; color: #4b5563; }
.stButton button, .stDownloadButton button { min-height: 2.45rem; padding: .15rem .8rem;
  font-size: .9rem; }
[data-testid="stNumberInputStepUp"], [data-testid="stNumberInputStepDown"] { display: none; }
[data-testid="stText"] { font-size: .78rem; line-height: 1.35; }
h3, [data-testid="stHeading"] h3 { font-size: 1.05rem !important; padding: .2rem 0 !important; }
[data-testid="stAlert"] { padding: .45rem .8rem; font-size: .88rem; }
[data-testid="stAlert"] p { font-size: .88rem; }
[data-testid="stCaptionContainer"] { font-size: .8rem; }
[data-testid="stExpander"] summary { padding: .35rem .8rem; font-size: .88rem; }
.mini-title { font-size: .75rem; font-weight: 700; color: #4b5563; text-transform: uppercase;
  letter-spacing: .04em; margin: .1rem 0 .25rem; }
.stats { display:grid; grid-template-columns: repeat(4, 1fr); gap:.5rem; margin:.2rem 0 .5rem; }
.stats div { background:#fff; border:1px solid var(--line); border-radius:10px; padding:.4rem .6rem; }
.stats span { display:block; font-size:.7rem; color:var(--muted); text-transform:uppercase; }
.stats b { font-size:1.05rem; color:var(--ink); }
.pstat { text-align:center; padding:0 .9rem; border-left:1px solid var(--line); }
.pstat span { display:block; font-size:.7rem; color:var(--muted); text-transform:uppercase; }
.pstat b { font-size:1.1rem; color:var(--ink); }
.pager { text-align:center; color:var(--muted); font-size:.85rem; }
[data-testid="stToolbarActions"], [data-testid="stMainMenu"], [data-testid="stAppDeployButton"],
[data-testid="stDecoration"] { display: none !important; }
[data-testid="stExpandSidebarButton"] { background:#0f4c81; color:#fff !important; border-radius:8px; }
[data-testid="stExpandSidebarButton"] * { color:#fff !important; }
header[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"] { background: #0b2540; }
[data-testid="stSidebar"] * { color: #e6edf5 !important; }
[data-testid="stSidebar"] [role="radiogroup"] label { padding: .4rem .6rem; border-radius: 8px;
  margin-bottom: 2px; width: 100%; }
[data-testid="stSidebar"] [role="radiogroup"] label:hover { background: rgba(255,255,255,.07); }
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] {
  background: rgba(255,255,255,.14); }
[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:first-child { display: none; }
[data-testid="stSidebar"] [data-testid="stRadioOption"] p { font-size: .98rem; font-weight: 500; }
.brand { display:flex; align-items:center; gap:.6rem; margin:0 0 1rem; }
.brand .logo { width:38px; height:38px; border-radius:10px; background:#e8f1fb;
  color:#0f4c81 !important; display:flex; align-items:center; justify-content:center;
  font-weight:800; font-size:1.05rem; }
.brand .t1 { font-weight:700; font-size:1.02rem; line-height:1.1; }
.brand .t2 { font-size:.78rem; opacity:.7; }
.side-note { font-size:.72rem; opacity:.75; border-top:1px solid rgba(255,255,255,.15);
  padding-top:.8rem; margin-top:1.2rem; }
.pcb { background: linear-gradient(160deg,#14532d,#0f3d22); border-radius: 14px; padding: .7rem .9rem;
  color:#d1fae5; box-shadow: inset 0 0 0 2px #1f6b3b; }
.pcb-top { display:flex; justify-content:space-between; font-size:.72rem; letter-spacing:.05em;
  text-transform:uppercase; opacity:.85; margin-bottom:.4rem; }
.pwr { color:#4b5563; } .pwr.on { color:#86efac; text-shadow:0 0 6px #22c55e; }
.pcb-row { display:flex; gap:1rem; align-items:flex-start; }
.pcb-side { display:flex; flex-direction:column; gap:.35rem; }
.pcb-item { display:flex; flex-direction:column; align-items:flex-start; }
.pcb-lbl { font-size:.66rem; opacity:.8; margin-top:.1rem; }
.pcb-bar { margin-top:.45rem; }
.buzz { background:#0b2a17; border:1px solid #1f6b3b; border-radius:999px; padding:.15rem .6rem;
  font-family:ui-monospace,monospace; font-size:.75rem; color:#fde68a; }
.verdict-chip { display:inline-block; color:#fff; font-weight:800; letter-spacing:.06em;
  border-radius:8px; padding:.2rem .6rem; font-size:.8rem; }
.verdict-chip.big { font-size:1.15rem; padding:.45rem .9rem; margin-bottom:.4rem; }
.bigscreen { border-radius:16px; color:#fff; text-align:center; padding:1.2rem 1rem; }
.bigscreen.off { background:#1f2937; color:#9ca3af; }
.bigscreen .sym { font-size:4.2rem; font-weight:800; line-height:1; width:5.4rem; height:5.4rem;
  border:5px solid rgba(255,255,255,.85); border-radius:50%; margin:0 auto .5rem;
  display:flex; align-items:center; justify-content:center; }
.bigscreen .v { font-size:1.7rem; font-weight:800; letter-spacing:.06em; }
.bigscreen .t { font-size:.95rem; margin-top:.25rem; } .bigscreen .t2 { font-size:.8rem; opacity:.85; margin-top:.4rem; }
.strip-wrap { display:flex; justify-content:center; background:#fff; border:1px solid var(--line);
  border-radius:12px; padding:.4rem; }
.strip-key { font-size:.82rem; color:#374151; margin-top:.4rem; }
.page-head { display:flex; justify-content:space-between; align-items:flex-end; gap:1rem;
  border-bottom:1px solid var(--line); padding-bottom:.55rem; margin-bottom:.4rem; }
.page-head h1 { font-size:1.35rem; margin:0; padding:0; color:var(--ink); font-weight:700; }
.page-head p { margin:.1rem 0 0; color:var(--muted); font-size:.85rem; }
.disclaimer { background:#fff7e6; color:#8a5a00; border:1px solid #f5d9a8; border-radius:999px;
  padding:.3rem .8rem; font-size:.8rem; font-weight:600; white-space:nowrap; }
.card { background:#fff; border:1px solid var(--line); border-radius:12px; padding:.75rem 1rem;
  box-shadow:0 1px 2px rgba(16,24,40,.04); margin-bottom:1rem; }
.card h4 { margin:.2rem 0 .4rem; color:var(--brand); }
.okpi { display:block; background:#fff; border:1px solid var(--line); border-radius:12px;
  padding:.5rem .8rem; box-shadow:0 1px 2px rgba(16,24,40,.04); margin-bottom:.2rem; }
.okpi .v { display:block; font-size:1.25rem; font-weight:700; color:var(--ink); line-height:1.25; }
.okpi .l { display:block; font-size:.76rem; color:var(--muted); text-transform:uppercase;
  letter-spacing:.03em; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.okpi.high { border-left:4px solid #c62828; } .okpi.defer { border-left:4px solid #e69500; }
.okpi.low { border-left:4px solid #2e7d32; } .okpi.blue { border-left:4px solid var(--brand); }
.prow { display:grid; grid-template-columns: 2.4fr 1.6fr .8fr 1.6fr 1.6fr .9fr; gap:.8rem;
  align-items:center; padding:.42rem .9rem; background:#fff; border:1px solid var(--line);
  border-radius:10px; font-size:.86rem; color:var(--ink); transition:all .12s ease; }
.prow.phead { background:transparent; border:none; color:var(--muted); font-size:.72rem;
  text-transform:uppercase; letter-spacing:.04em; padding:0 .9rem; font-weight:600; }
.pcell { display:flex; align-items:center; gap:.7rem; line-height:1.25; }
.avatar.sm { width:30px; height:30px; font-size:.75rem; flex:none; }
.prow .go { color:var(--brand); font-weight:600; text-align:right; }
.prow.phead .go { color:var(--muted); }
[class*="st-key-ptrow_"] { position:relative; gap:0 !important; margin-bottom:-.6rem; }
[class*="st-key-ptrow_"] .prow { margin-bottom:.45rem; }
[class*="st-key-ptrow_"] [data-testid="stElementContainer"]:has(.stButton) {
  position:absolute; inset:0; z-index:3; margin:0; }
[class*="st-key-ptrow_"] [data-testid="stElementContainer"]:has(.stButton) *,
[class*="st-key-ptrow_"] [data-testid="stElementContainer"]:has(.stButton) {
  width:100% !important; max-width:none !important; height:100% !important; }
[class*="st-key-ptrow_"] .stButton button { opacity:0; cursor:pointer; }
[class*="st-key-ptrow_"]:hover .prow { border-color:#93b4d6; box-shadow:0 4px 14px rgba(15,76,129,.10);
  transform:translateY(-1px); }
.day { margin:.3rem 0 .3rem; font-weight:700; color:var(--ink); font-size:.95rem; }
.day span { color:var(--muted); font-weight:500; font-size:.85rem; margin-left:.4rem; }
.section-title { font-size:1rem; font-weight:700; color:var(--ink); }
.section-title .count { background:#e8f1fb; color:var(--brand); border-radius:999px;
  padding:.05rem .55rem; font-size:.85rem; margin-left:.3rem; }
.section-sub { color:var(--muted); font-size:.9rem; margin:.3rem 0 .6rem; }
.empty { border:1.5px dashed #cbd5e1; border-radius:12px; padding:1.4rem; text-align:center;
  color:var(--muted); background:#fff; margin:1rem 0; }
.profile { display:flex; align-items:center; gap:1rem; }
.avatar { width:44px; height:44px; border-radius:50%; background:#e8f1fb; color:var(--brand);
  display:flex; align-items:center; justify-content:center; font-weight:700; font-size:1.2rem; }
.who { flex:1; } .pname { font-size:1.15rem; font-weight:700; color:var(--ink); }
.pmeta { color:var(--muted); font-size:.88rem; } .pnotes { font-size:.88rem; margin-top:.2rem; }
.pid { font-family:ui-monospace,monospace; font-size:.76rem; color:#475569; background:#f1f5f9;
  padding:.05rem .4rem; border-radius:6px; }
.latest { text-align:right; } .latest .lbl { font-size:.75rem; color:var(--muted);
  text-transform:uppercase; margin-bottom:.25rem; }
.chip { display:inline-block; padding:.28rem .75rem; border-radius:999px; font-weight:600;
  font-size:.85rem; }
.chip-high { background:#fdecea; color:#b71c1c; } .chip-low { background:#e8f5e9; color:#1b5e20; }
.chip-defer { background:#fff4e0; color:#a35f00; } .chip-none { background:#f1f5f9; color:#64748b; }
.risk { border-radius:12px; padding:.7rem 1rem; color:#fff; display:flex;
  justify-content:space-between; align-items:center; gap:1rem; margin-bottom:.4rem; }
.screen-pill { display:inline-block; background:rgba(255,255,255,.22); border:1px solid rgba(255,255,255,.6);
  border-radius:999px; font-size:.72rem; font-weight:800; letter-spacing:.06em; padding:.1rem .55rem;
  vertical-align:middle; margin-left:.4rem; }
.risk .big { font-size:1.25rem; font-weight:700; } .risk .small { opacity:.9; font-size:.9rem; }
.risk .pct { font-size:1.7rem; font-weight:800; text-align:right; line-height:1; }
.risk .pctl { font-size:.75rem; opacity:.9; text-align:right; }
.bar { height:10px; background:#e5e7eb; border-radius:999px; position:relative; margin:.3rem 0 .6rem; }
.bar .fill { height:10px; border-radius:999px; }
.bar .mark { position:absolute; top:-4px; width:2px; height:18px; background:#111827; left:50%; }
.stTabs [data-baseweb="tab-list"] { gap:.4rem; border-bottom:1px solid var(--line); }
.stTabs [data-baseweb="tab"] { padding:.3rem .8rem; font-weight:600; font-size:.9rem; }
div[data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:12px; overflow:hidden; }
.stButton button, .stDownloadButton button { border-radius:8px; font-weight:600; }
</style>
"""


def page_header(title, subtitle):
    st.markdown(f"<div class='page-head'><div><h1>{title}</h1><p>{subtitle}</p></div>"
                f"<span class='disclaimer'>⚠ {C.DISCLAIMER}</span></div>",
                unsafe_allow_html=True)


def kpi(col, label, value, tone="blue"):
    shown = (f"<span class='cnt' style='--t:{value}'>{value}</span>"
             if isinstance(value, (int, np.integer)) and not isinstance(value, bool) else value)
    col.markdown(f"<div class='okpi {tone}'><div class='l'>{label}</div>"
                 f"<div class='v'>{shown}</div></div>", unsafe_allow_html=True)


PAGE_SIZE = 6
PAGES = {"Patients": page_patients, "Quick check": page_quick, "Scan upload": page_scan,
         "Model performance": page_performance, "About": page_about}


def main():
    theme = (Path(__file__).parent / "theme.css").read_text(encoding="utf-8")
    st.markdown(CSS + f"<style>{theme}</style>", unsafe_allow_html=True)
    with st.sidebar:
        st.markdown("<div class='brand'><div class='logo'>OR</div><div><div class='t1'>"
                    "Ovarian Risk</div><div class='t2'>AI screening demo</div>"
                    "</div></div>", unsafe_allow_html=True)
        if "nav" not in st.session_state:               # a refresh keeps the page that was open
            if st.query_params.get("pid"):
                st.session_state["nav"] = "Patients"
            elif st.query_params.get("page") in PAGES:
                st.session_state["nav"] = st.query_params.get("page")
        page = st.radio("Navigation", list(PAGES), key="nav", label_visibility="collapsed",
                        format_func=lambda p: p)
        sidebar_account(_SIGNED_IN_AS)
        st.markdown("<div class='live'><i></i> Models loaded · DNN + XGBoost</div>",
                    unsafe_allow_html=True)
        st.markdown(f"<div class='side-note'><b>{C.DISCLAIMER}</b><br>Main model: DNN, "
                    f"with a 25-model XGBoost uncertainty check, trained on 279 real patients (Lu et al.). Results on screen are "
                    f"for research and demonstration only.</div>", unsafe_allow_html=True)
    if page != "Patients" and "pid" in st.query_params:
        del st.query_params["pid"]
    if st.query_params.get("page") != page:
        st.query_params["page"] = page
    return PAGES[page]()


main()
