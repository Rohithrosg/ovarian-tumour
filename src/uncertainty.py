"""25-model bootstrap XGBoost ensemble and the defer rule.
Research prototype. Not a medical diagnosis."""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src import config as C
from src.data import load_split
from src.evaluate import METRICS, metrics
from src.models import make_model

N_MODELS = 25
TAU_GRID = np.round(np.arange(0.50, 0.95 + 1e-9, 0.01), 2)
RC_TAUS = [0.50, 0.70, 0.80, 0.90, 0.95]
MIN_ACC, MIN_COV = 0.90, 0.60

HIGH, LOW, DEFER = "HIGH risk", "LOW risk", "Further Medical Evaluation Required"
DEVICE_LABEL = {HIGH: "HIGH", LOW: "LOW", DEFER: "DEFER"}


def decide(p: float, s: float, tau: float, s_max: float) -> str:
    """Defer if max(p, 1-p) < tau OR s > s_max; else HIGH if p >= 0.5, LOW otherwise."""
    if max(p, 1 - p) < tau or s > s_max:
        return DEFER
    return HIGH if p >= 0.5 else LOW


def fit_ensemble(X, y, n_models=N_MODELS, seed=C.SEED):
    X = pd.DataFrame(X).reset_index(drop=True)
    y = np.asarray(y)
    models = []
    for m in range(n_models):
        rng = np.random.default_rng(seed + m)
        idx = rng.integers(0, len(y), len(y))
        model = make_model("XGBoost", seed=seed + m)
        model.fit(X.iloc[idx], y[idx])
        models.append(model)
    return models


def predict_ensemble(models, X):
    """Return (p, s): mean probability and population SD (ddof=0) across models."""
    P = np.column_stack([m.predict_proba(X)[:, 1] for m in models])
    return P.mean(axis=1), P.std(axis=1, ddof=0)


def oof_predictions(X, y, seed=C.SEED):
    p = np.zeros(len(y))
    s = np.zeros(len(y))
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for tr, te in skf.split(X, y):
        ens = fit_ensemble(X.iloc[tr], y[tr], seed=seed)
        p[te], s[te] = predict_ensemble(ens, X.iloc[te])
    return p, s


def retained_mask(p, s, tau, s_max):
    return (np.maximum(p, 1 - p) >= tau) & (s <= s_max)


def choose_thresholds(y, p, s):
    s_max = float(np.percentile(s, 90))
    rows = []
    for tau in TAU_GRID:
        keep = retained_mask(p, s, tau, s_max)
        cov = keep.mean()
        acc = ((p[keep] >= 0.5).astype(int) == y[keep]).mean() if keep.any() else np.nan
        rows.append({"tau": tau, "coverage": cov, "accuracy_retained": acc})
    grid = pd.DataFrame(rows)
    ok = grid[(grid["accuracy_retained"] >= MIN_ACC) & (grid["coverage"] >= MIN_COV)]
    if ok.empty:
        raise RuntimeError("No tau in 0.50..0.95 gives accuracy >= 0.90 with coverage >= 60%. "
                           "Stop and report (CLAUDE.md).")
    return float(ok["tau"].min()), s_max, grid


def risk_coverage(y, p, s, s_max, taus=RC_TAUS):
    rows = []
    for tau in taus:
        keep = retained_mask(p, s, tau, s_max)
        pred = (p >= 0.5).astype(int)
        row = {"tau": tau, "s_max": s_max, "retained": int(keep.sum()),
               "deferred": int((~keep).sum()), "coverage": keep.mean()}
        if keep.any():
            m = metrics(y[keep], p[keep])
            row.update({"accuracy_retained": m["accuracy"], "recall_retained": m["recall"],
                        "specificity_retained": m["specificity"],
                        "errors_retained": int((pred[keep] != y[keep]).sum())})
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    C.set_seeds()
    X_dev, y_dev, X_hold, y_hold, _, hold_ids = load_split()

    # 1. thresholds from out-of-fold development predictions only
    p_oof, s_oof = oof_predictions(X_dev, y_dev)
    tau, s_max, grid = choose_thresholds(y_dev, p_oof, s_oof)
    grid.to_csv(C.TABLES_DIR / "tau_grid_oof.csv", index=False)
    C.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    thr = {"tau": tau, "s_max": s_max, "source": "out-of-fold development predictions (5-fold)",
           "oof_coverage": float(retained_mask(p_oof, s_oof, tau, s_max).mean())}
    (C.MODELS_DIR / "thresholds.json").write_text(json.dumps(thr, indent=2))
    print(f"Chosen on development OOF only: tau = {tau:.2f}, s_max = {s_max:.4f}, "
          f"OOF coverage = {thr['oof_coverage']:.3f}")
    print(grid.head(6).round(3).to_string(index=False))

    # 2. final ensemble on all development data, saved before touching hold-out
    ens = fit_ensemble(X_dev, y_dev)
    joblib.dump(ens, C.MODELS_DIR / "ensemble.joblib")

    # 3. only now score the hold-out set
    p, s = predict_ensemble(ens, X_hold)
    m = metrics(y_hold, p)
    keep = retained_mask(p, s, tau, s_max)
    print("\nEnsemble on hold-out (all 70, threshold 0.5): " +
          ", ".join(f"{k} {m[k]:.3f}" for k in METRICS))
    print(f"Deferred ('{DEFER}'): {int((~keep).sum())}/70")
    rc = risk_coverage(y_hold, p, s, s_max)
    rc.to_csv(C.TABLES_DIR / "table4_risk_coverage.csv", index=False)
    print("\nRisk-coverage on hold-out (s_max fixed):")
    print(rc.round(3).to_string(index=False))
    decisions = [decide(pi, si, tau, s_max) for pi, si in zip(p, s)]
    pd.DataFrame({"SUBJECT_ID": hold_ids, "y": y_hold, "p": p, "s": s,
                  "decision": decisions}).to_csv(C.TABLES_DIR / "holdout_ensemble.csv",
                                                 index=False)
    dfp = pd.DataFrame({"id": hold_ids, "y": y_hold, "p": p.round(3), "s": s.round(3)})
    print("\nDeferred patients:")
    print(dfp[~keep].to_string(index=False))
    print(C.DISCLAIMER)


if __name__ == "__main__":
    main()


def decide_main(p_dnn: float, p_ens: float, s: float, tau: float, s_max: float) -> str:
    """Decision when the DNN is the main model (extension, not in the paper).

    The paper's deferral rule runs on the XGBoost ensemble (p_ens, s). If it does not defer,
    the label comes from the DNN probability. If the DNN and the ensemble are on opposite sides
    of 0.5 the models disagree, so the case is deferred too.
    """
    if decide(p_ens, s, tau, s_max) == DEFER or (p_dnn >= 0.5) != (p_ens >= 0.5):
        return DEFER
    return HIGH if p_dnn >= 0.5 else LOW
