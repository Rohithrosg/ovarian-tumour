"""Plain-language insight for one result, built only from real data and the trained models.

Nothing here is a new prediction. It explains and puts the result in context:
  - percentile of each key value among the 279 development patients,
  - the most similar development patients (case-based reasoning, development set only),
  - a plain-language summary built by fixed rules from the SHAP values and the model votes.
The hold-out set is never used. Research prototype. Not a medical diagnosis.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.stats import skew

from src import config as C
from src.data import load_split

KEY = ["HE4", "CA125", "CEA", "AFP", "CA19-9", "NEU", "Age"]
N_SIMILAR_FEATURES = 12
SKEW_LIMIT = 1.5


@lru_cache(maxsize=1)
def _reference():
    """Development-set reference: values, labels, ids, per-feature transform and importance."""
    from src.models import load_model
    X_dev, y_dev, _, _, dev_ids, _ = load_split()
    xgb = load_model("XGBoost")                       # trained on the development set only
    imp = pd.Series(xgb.feature_importances_, index=X_dev.columns).sort_values(ascending=False)
    top = list(imp.index[:N_SIMILAR_FEATURES])
    log_cols = [c for c in top if X_dev[c].notna().sum() > 3 and X_dev[c].min() >= 0
                and skew(X_dev[c].dropna()) > SKEW_LIMIT]
    T = X_dev[top].copy()
    for c in log_cols:
        T[c] = np.log1p(T[c])
    med = T.median()
    T = T.fillna(med)
    mu, sd = T.mean(), T.std(ddof=0).replace(0, 1.0)
    Z = ((T - mu) / sd).to_numpy()
    return {"X": X_dev, "y": np.asarray(y_dev), "ids": np.asarray(dev_ids), "top": top,
            "log_cols": log_cols, "med": med, "mu": mu, "sd": sd, "Z": Z}


def percentile_context(vals: dict, keys=KEY) -> list[dict]:
    """Where each value sits among the development patients (0-100). Blank values are skipped."""
    ref = _reference()
    out = []
    for k in keys:
        v = vals.get(k)
        if v is None or (isinstance(v, float) and np.isnan(v)) or k not in ref["X"]:
            continue
        col = ref["X"][k].dropna().to_numpy()
        pct = float((col <= v).mean() * 100)
        mal = ref["X"].loc[ref["y"] == 1, k].median()
        ben = ref["X"].loc[ref["y"] == 0, k].median()
        out.append({"feature": k, "value": float(v), "percentile": pct,
                    "median_malignant": float(mal), "median_benign": float(ben)})
    return out


def nearest_cases(vals: dict, k: int = 5) -> dict:
    """The k development patients closest to this patient on the 12 most important markers.

    Distance: Euclidean on standardised values (log1p first for the skewed markers); a blank
    value counts as the development median. Returns the neighbours and the share malignant.
    """
    ref = _reference()
    q = pd.Series({c: vals.get(c, np.nan) for c in ref["top"]}, dtype=float)
    for c in ref["log_cols"]:
        q[c] = np.log1p(q[c]) if pd.notna(q[c]) and q[c] >= 0 else q[c]
    q = q.fillna(ref["med"])
    z = ((q - ref["mu"]) / ref["sd"]).to_numpy()
    d = np.sqrt(((ref["Z"] - z) ** 2).sum(axis=1))
    idx = np.argsort(d, kind="stable")[:k]
    rows = [{"subject_id": int(ref["ids"][i]), "recorded": "malignant" if ref["y"][i] == 1
             else "benign", "distance": float(d[i]),
             **{c: float(ref["X"].iloc[i][c]) if pd.notna(ref["X"].iloc[i][c]) else None
                for c in ("HE4", "CA125", "Age")}} for i in idx]
    n_mal = sum(r["recorded"] == "malignant" for r in rows)
    return {"cases": rows, "n_malignant": n_mal, "k": k, "features": ref["top"]}


def _fmt(v: float) -> str:
    return f"{v:,.0f}" if abs(v) >= 100 else f"{v:,.1f}"


def plain_summary(result: dict, vals: dict) -> list[str]:
    """A few plain sentences, written by fixed rules (no language model)."""
    p = result["p"]
    label = {"HIGH risk": "HIGH risk of malignancy", "LOW risk": "LOW risk of malignancy",
             }.get(result["decision"], "uncertain, so it is referred for further evaluation")
    pct = ">99%" if p >= 0.995 else "<1%" if p <= 0.005 else f"{p * 100:.0f}%"
    out = [f"The main AI model puts the chance that this tumour is malignant at "
           f"{pct}: {label}."]
    votes = result.get("votes_xgb")
    if votes:
        n_mal = int(sum(v >= 0.5 for v in votes))
        out.append(f"{n_mal} of the {len(votes)} XGBoost check models also lean malignant, "
                   f"{len(votes) - n_mal} lean benign "
                   f"({'they agree closely' if result['s'] <= result['s_max'] else 'they disagree'}"
                   f", s = {result['s']:.3f}).")
    ctx = {c["feature"]: c for c in percentile_context(vals, list(result["shap_values"]))}
    drivers = sorted(result["shap_values"].items(), key=lambda kv: -abs(kv[1]))
    for name, sv in drivers[:3]:
        direction = "towards malignant" if sv > 0 else "towards benign"
        if name in ctx:
            c = ctx[name]
            where = (f"{_fmt(c['value'])}, higher than {c['percentile']:.0f}% of the training "
                     f"patients" if c["percentile"] >= 50 else
                     f"{_fmt(c['value'])}, lower than {100 - c['percentile']:.0f}% of the "
                     f"training patients")
            out.append(f"{name} is {where}; this pushes the result {direction} ({sv:+.2f}).")
        else:
            out.append(f"{name} was not measured; the model treats this as a signal that pushes "
                       f"the result {direction} ({sv:+.2f}).")
    if result["missing"] and len(result["missing"]) >= 10:
        out.append(f"{len(result['missing'])} of 48 values are blank, so be careful with this "
                   f"result.")
    out.append(C.DISCLAIMER)
    return out
