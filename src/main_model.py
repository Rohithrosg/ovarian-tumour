"""Main model of this project: the DNN. Research prototype. Not a medical diagnosis.

Trains the main DNN on the 279 development patients only, saves it, then scores the 70-patient
hold-out set once (threshold 0.5, 2000-resample bootstrap CI), alone and inside the decision rule
of `decide_main` (paper deferral rule on the XGBoost ensemble + DNN label).
Nothing here is tuned on the hold-out set.
"""
import json

import joblib
import pandas as pd

from src import config as C
from src.data import load_split
from src.evaluate import METRICS, bootstrap_ci, metrics
from src.models import make_main_dnn, save_main_dnn
from src.uncertainty import DEFER, HIGH, decide_main, predict_ensemble


def main():
    C.set_seeds()
    X_dev, y_dev, X_hold, y_hold, _, ids = load_split()
    model = make_main_dnn().fit(X_dev, y_dev)
    save_main_dnn(model)
    p = model.predict_proba(X_hold)[:, 1]
    r, ci = metrics(y_hold, p), bootstrap_ci(y_hold, p)
    pred = (p >= 0.5).astype(int)
    row = {"model": "DNN (main)", "TP": int(((pred == 1) & (y_hold == 1)).sum()),
           "FN": int(((pred == 0) & (y_hold == 1)).sum()),
           "FP": int(((pred == 1) & (y_hold == 0)).sum()),
           "TN": int(((pred == 0) & (y_hold == 0)).sum())}
    for k in METRICS:
        row[k], row[f"{k}_lo"], row[f"{k}_hi"] = r[k], *ci[k]
    pd.DataFrame([row]).to_csv(C.TABLES_DIR / "table_main_dnn_holdout.csv", index=False)
    print("Main DNN, hold-out (n=70, threshold 0.5):")
    print(f"  TP{row['TP']} FN{row['FN']} FP{row['FP']} TN{row['TN']}  " + "  ".join(
        f"{k} {r[k]:.3f} ({ci[k][0]:.3f}-{ci[k][1]:.3f})" for k in METRICS))

    thr = json.loads((C.MODELS_DIR / "thresholds.json").read_text())
    ens = joblib.load(C.MODELS_DIR / "ensemble.joblib")
    p_ens, s = predict_ensemble(ens, X_hold)
    dec = [decide_main(a, b, c, thr["tau"], thr["s_max"]) for a, b, c in zip(p, p_ens, s)]
    out = pd.DataFrame({"SUBJECT_ID": ids, "y": y_hold, "p_dnn": p, "p_ensemble": p_ens,
                        "s": s, "decision": dec})
    out.to_csv(C.TABLES_DIR / "main_dnn_decisions.csv", index=False)
    keep = out.decision != DEFER
    lab = (out.decision == HIGH).astype(int)
    acc_keep = float((lab[keep] == out.y[keep]).mean()) if keep.any() else float("nan")
    print(f"Combined rule: deferred {int((~keep).sum())}/70; accuracy on the {int(keep.sum())} "
          f"kept cases {acc_keep:.3f}")
    print(C.DISCLAIMER)


if __name__ == "__main__":
    main()
