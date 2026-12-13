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


def bootstrap_ci(y, p, n_boot=2000, seed=C.SEED):
    """Percentile bootstrap 95% CI for all six metrics."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    p = np.asarray(p)
    draws = {k: [] for k in METRICS}
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        m = metrics(y[idx], p[idx])
        for k in METRICS:
            draws[k].append(m[k])
    return {k: (np.nanpercentile(v, 2.5), np.nanpercentile(v, 97.5)) for k, v in draws.items()}


def run_holdout(X_dev, y_dev, X_hold, y_hold, hold_ids, names=MODEL_NAMES):
    """Refit on all development data, evaluate once on the hold-out set at threshold 0.5."""
    from sklearn.metrics import roc_curve
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src.models import save_model

    C.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    C.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    rows, preds = [], {"SUBJECT_ID": hold_ids, "y": y_hold}
    fig, ax = plt.subplots(figsize=(6, 6))
    for name in names:
        model, p = fit_predict(name, X_dev, y_dev, X_hold)
        save_model(model, name)
        preds[name] = p
        m = metrics(y_hold, p)
        ci = bootstrap_ci(y_hold, p)
        tn, fp, fn, tp = confusion_matrix(y_hold, (p >= 0.5).astype(int), labels=[0, 1]).ravel()
        row = {"model": name, "TP": tp, "FN": fn, "FP": fp, "TN": tn}
        for k in METRICS:
            row[k] = m[k]
            row[f"{k}_lo"], row[f"{k}_hi"] = ci[k]
        rows.append(row)
        fpr, tpr, _ = roc_curve(y_hold, p)
        ax.plot(fpr, tpr, label=f"{name} (AUC {m['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("False positive rate (1 - specificity)")
    ax.set_ylabel("True positive rate (sensitivity)")
    ax.set_title("ROC, hold-out set (n=70)")
    ax.legend(loc="lower right")
    fig.text(0.5, 0.005, C.DISCLAIMER, ha="center", fontsize=8, color="gray")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(C.FIGURES_DIR / "fig2_roc.png", dpi=150)
    plt.close(fig)
    table = pd.DataFrame(rows)
    table.to_csv(C.TABLES_DIR / "table3_holdout.csv", index=False)
    pd.DataFrame(preds).to_csv(C.TABLES_DIR / "holdout_predictions.csv", index=False)
    print("Confusion matrices (hold-out, threshold 0.5, malignant = positive):")
    print(table[["model", "TP", "FN", "FP", "TN"]].to_string(index=False))
    print("\nHold-out metrics with 95% bootstrap CI (2000 resamples):")
    show = pd.DataFrame({"model": table["model"]})
    for k in METRICS:
        show[k] = [f"{r[k]:.3f} ({r[k + '_lo']:.3f}-{r[k + '_hi']:.3f})" for _, r in table.iterrows()]
    print(show.to_string(index=False))
    return table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["cv", "holdout", "all"], default="all")
    args = ap.parse_args()
    C.set_seeds()
    X_dev, y_dev, X_hold, y_hold, _, hold_ids = load_split()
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
        run_holdout(X_dev, y_dev, X_hold, y_hold, hold_ids)
    print(C.DISCLAIMER)


if __name__ == "__main__":
    main()
