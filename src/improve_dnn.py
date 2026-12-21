"""DNN improvement experiment (NOT in the paper). Research prototype. Not a medical diagnosis.

Honest protocol, same as src/improve.py:
1. Every variant is scored with the paper's 5x5 repeated stratified CV on the 279 development
   patients. Nothing is tuned on the 70-patient hold-out set.
2. The variant is chosen by a rule fixed before looking at the hold-out: highest mean CV
   ROC-AUC, then highest mean CV accuracy.
3. Only the paper DNN and the chosen variant are then scored once on the hold-out set.
"""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import config as C
from src.data import load_split
from src.evaluate import METRICS, bootstrap_ci, cv_splits, metrics
from src.models import BagDNN, KerasDNN, SkewLog, make_model

def _pipe(clf, log):
    steps = ([("log", SkewLog())] if log else []) + [
        ("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()), ("clf", clf)]
    return Pipeline(steps)


def candidates():
    return {
        "DNN (paper)": make_model("DNN"),
        "DNN + log markers": _pipe(KerasDNN(), True),
        "DNN x5 seeds": _pipe(BagDNN(), False),
        "DNN + log markers x5 seeds": _pipe(BagDNN(), True),
    }


def main():
    C.set_seeds()
    X_dev, y_dev, X_hold, y_hold, _, _ = load_split()
    folds = cv_splits(y_dev)
    rows = []
    for name, est in candidates().items():
        for f, (tr, te) in enumerate(folds):
            m = clone(est).fit(X_dev.iloc[tr], y_dev[tr])
            p = m.predict_proba(X_dev.iloc[te])[:, 1]
            rows.append({"model": name, "fold": f, **metrics(y_dev[te], p)})
        g = pd.DataFrame([r for r in rows if r["model"] == name])
        print(f"{name:30s} CV acc {g.accuracy.mean():.3f} ± {g.accuracy.std():.3f}   "
              f"AUC {g.roc_auc.mean():.3f} ± {g.roc_auc.std():.3f}", flush=True)
    cv = pd.DataFrame(rows)
    cv.to_csv(C.TABLES_DIR / "improve_dnn_cv_folds.csv", index=False)
    summ = cv.groupby("model", sort=False)[METRICS].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ = summ.reset_index()
    summ.to_csv(C.TABLES_DIR / "improve_dnn_cv.csv", index=False)
    chosen = summ.sort_values(["roc_auc_mean", "accuracy_mean"], ascending=False).iloc[0]["model"]
    print(f"\nChosen by CV rule (AUC, then accuracy): {chosen}")

    out = []
    for name in dict.fromkeys(["DNN (paper)", chosen]):
        m = clone(candidates()[name]).fit(X_dev, y_dev)
        p = m.predict_proba(X_hold)[:, 1]
        r, ci = metrics(y_hold, p), bootstrap_ci(y_hold, p)
        pred = (p >= 0.5).astype(int)
        row = {"model": name, "chosen": name == chosen}
        for k in METRICS:
            row[k], row[f"{k}_lo"], row[f"{k}_hi"] = r[k], *ci[k]
        row.update(TP=int(((pred == 1) & (y_hold == 1)).sum()), FN=int(((pred == 0) & (y_hold == 1)).sum()),
                   FP=int(((pred == 1) & (y_hold == 0)).sum()), TN=int(((pred == 0) & (y_hold == 0)).sum()))
        out.append(row)
    hold = pd.DataFrame(out)
    hold.to_csv(C.TABLES_DIR / "improve_dnn_holdout.csv", index=False)
    print("\nHold-out (n=70, threshold 0.5), 95% bootstrap CI:")
    for _, r in hold.iterrows():
        print(f"{r['model']:30s} TP{r.TP} FN{r.FN} FP{r.FP} TN{r.TN} acc {r.accuracy:.3f} "
              f"({r.accuracy_lo:.3f}-{r.accuracy_hi:.3f}) AUC {r.roc_auc:.3f} "
              f"({r.roc_auc_lo:.3f}-{r.roc_auc_hi:.3f}) sens {r.recall:.3f} spec {r.specificity:.3f}")
    print(C.DISCLAIMER)


if __name__ == "__main__":
    main()
