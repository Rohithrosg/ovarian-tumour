"""Cross-validation and hold-out evaluation. Research prototype. Not a medical diagnosis."""
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import RepeatedStratifiedKFold

from src import config as C
from src.data import load_split
from src.models import MODEL_NAMES, make_model

METRICS = ["accuracy", "precision", "recall", "specificity", "f1", "roc_auc"]


def metrics(y, p, threshold=0.5) -> dict:
    y = np.asarray(y).astype(int)
    pred = (np.asarray(p) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) else 0.0,
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan,
    }


def cv_splits(y):
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=C.SEED)
    return list(rskf.split(np.zeros(len(y)), y))


def fit_predict(name, X_tr, y_tr, X_te, seed=C.SEED):
    m = make_model(name, seed=seed)
    m.fit(X_tr, y_tr)
    return m, m.predict_proba(X_te)[:, 1]


def run_cv(X, y, names=MODEL_NAMES):
    """5x5 repeated stratified CV on development data. Returns per-fold dataframe."""
    rows = []
    for fold, (tr, te) in enumerate(cv_splits(y)):
        for name in names:
            _, p = fit_predict(name, X.iloc[tr], y[tr], X.iloc[te])
            rows.append({"model": name, "fold": fold, **metrics(y[te], p)})
        print(f"fold {fold + 1}/25 done", flush=True)
    return pd.DataFrame(rows)


def summarise_cv(folds: pd.DataFrame) -> pd.DataFrame:
    out = []
    for name, g in folds.groupby("model", sort=False):
        row = {"model": name}
        for k in METRICS:
            row[f"{k}_mean"] = g[k].mean()
            row[f"{k}_sd"] = g[k].std(ddof=1)
        out.append(row)
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["cv", "holdout", "all"], default="all")
    args = ap.parse_args()
    C.set_seeds()
    X_dev, y_dev, X_hold, y_hold, _, _ = load_split()
    C.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    if args.part in ("cv", "all"):
        folds = run_cv(X_dev, y_dev)
        folds.to_csv(C.TABLES_DIR / "cv_folds.csv", index=False)
        table = summarise_cv(folds)
        table.to_csv(C.TABLES_DIR / "table2_cv.csv", index=False)
        show = pd.DataFrame({"model": table["model"]})
        for k in METRICS:
            show[k] = [f"{m:.3f} ± {s:.3f}" for m, s in zip(table[f"{k}_mean"], table[f"{k}_sd"])]
        print(show.to_string(index=False))
    if args.part in ("holdout", "all"):
        try:
            from src.holdout import run_holdout
        except ImportError:
            print("Hold-out evaluation is added in Phase 3.")
        else:
            run_holdout(X_dev, y_dev, X_hold, y_hold)
    print(C.DISCLAIMER)


if __name__ == "__main__":
    main()
