"""One patient in; p, s, decision and SHAP values out. Research prototype. Not a medical diagnosis."""
import json
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from src import config as C
from src.data import feature_columns, load_clean
from src.models import load_main_dnn, load_model
from src.uncertainty import DEVICE_LABEL, decide_main, predict_ensemble


@lru_cache(maxsize=1)
def _artifacts():
    import shap
    xgb = load_model("XGBoost")
    ens = joblib.load(C.MODELS_DIR / "ensemble.joblib")
    thr = json.loads((C.MODELS_DIR / "thresholds.json").read_text())
    feats = feature_columns(load_clean())
    return xgb, ens, thr, feats, shap.TreeExplainer(xgb), load_main_dnn()


def features() -> list:
    return _artifacts()[3]


def to_frame(patient) -> pd.DataFrame:
    """Accept a dict or a one-row DataFrame; return one row with the 48 features in order."""
    feats = features()
    df = pd.DataFrame([patient]) if isinstance(patient, dict) else pd.DataFrame(patient).copy()
    if len(df) != 1:
        raise ValueError(f"Expected one patient, got {len(df)} rows")
    unknown = [c for c in df.columns if c not in feats and c not in (C.ID_COL, C.LABEL_COL,
                                                                       C.RAW_LABEL_COL)]
    if unknown:
        raise ValueError(f"Unknown columns: {unknown}")
    row = df.reindex(columns=feats)
    return row.apply(pd.to_numeric, errors="raise").astype(float)


def predict(patient) -> dict:
    xgb, ens, thr, feats, explainer, dnn = _artifacts()
    X = to_frame(patient)
    p_ens, s = predict_ensemble(ens, X)
    p_ens, s = float(p_ens[0]), float(s[0])
    p = float(dnn.predict_proba(X)[0, 1])          # main model: DNN
    decision = decide_main(p, p_ens, s, thr["tau"], thr["s_max"])
    ex = explainer(X)
    votes_xgb = [float(m.predict_proba(X)[0, 1]) for m in ens]
    Xt = dnn[:-1].transform(X)
    votes_dnn = [float(n.predict_proba(Xt)[0, 1]) for n in dnn.named_steps["clf"].nets_]
    p_single = float(xgb.predict_proba(X)[0, 1])
    return {
        "p": p, "p_ens": p_ens, "s": s, "decision": decision, "device_label": DEVICE_LABEL[decision],
        "tau": thr["tau"], "s_max": thr["s_max"],
        "xgb_p": p_single, "votes_xgb": votes_xgb, "votes_dnn": votes_dnn,
        "shap_values": dict(zip(feats, ex.values[0].tolist())),
        "shap_base": float(np.ravel(ex.base_values)[0]),
        "shap_explanation": ex[0],
        "missing": [f for f in feats if np.isnan(X.iloc[0][f])],
        "disclaimer": C.DISCLAIMER,
    }


if __name__ == "__main__":
    from src.data import load_split
    _, _, X_hold, y_hold, _, ids = load_split()
    r = predict(X_hold.iloc[[0]])
    print(f"SUBJECT_ID {ids[0]}: p={r['p']:.3f} s={r['s']:.3f} -> {r['decision']}")
    top = sorted(r["shap_values"].items(), key=lambda kv: -abs(kv[1]))[:5]
    print("Top SHAP:", ", ".join(f"{k} {v:+.2f}" for k, v in top))
    print(C.DISCLAIMER)
