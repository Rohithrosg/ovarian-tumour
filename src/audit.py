"""Label audit, removal test and label-noise test (XGBoost, development set).
Research prototype. Not a medical diagnosis."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config as C
from src.data import load_split
from src.evaluate import cv_splits, fit_predict, metrics

FLAG_BELOW = 0.10
NOISE_RATES = [0.0, 0.05, 0.10, 0.20, 0.30]
NOISE_RUNS = 10
MODEL = "XGBoost"


def basic_checks(X, y, ids):
    out = {}
    dup = X.duplicated(keep=False)
    out["duplicate_rows"] = ids[dup.to_numpy()].tolist()
    problems = []
    for c in X.columns:
        neg = X[c] < 0
        if neg.any():
            problems.append(f"{c} negative for IDs {ids[neg.to_numpy()].tolist()}")
        if c.endswith("%"):
            hi = X[c] > 100
            if hi.any():
                problems.append(f"{c} > 100 for IDs {ids[hi.to_numpy()].tolist()}")
    bad_age = (X["Age"] < 10) | (X["Age"] > 100)
    if bad_age.any():
        problems.append(f"Age outside 10-100 for IDs {ids[bad_age.to_numpy()].tolist()}")
    bad_meno = ~X["Menopause"].isin([0, 1]) & X["Menopause"].notna()
    if bad_meno.any():
        problems.append(f"Menopause not 0/1 for IDs {ids[bad_meno.to_numpy()].tolist()}")
    out["impossible_values"] = problems
    med = pd.DataFrame({cls: X.loc[y == v, ["Age", "HE4", "CA125"]].median()
                        for cls, v in (("benign", 0), ("malignant", 1))}).T
    out["class_medians"] = med
    return out


def oof_recorded_class_prob(X, y):
    """Mean out-of-fold P(recorded class) over the 5x5 CV (each patient is tested 5 times)."""
    total = np.zeros(len(y))
    count = np.zeros(len(y))
    for tr, te in cv_splits(y):
        _, p = fit_predict(MODEL, X.iloc[tr], y[tr], X.iloc[te])
        total[te] += np.where(y[te] == 1, p, 1 - p)
        count[te] += 1
    return total / count


def holdout_score(X_tr, y_tr, X_hold, y_hold, seed=C.SEED):
    """Same function for baseline and removal run, so the baseline equals table3."""
    _, p = fit_predict(MODEL, X_tr, y_tr, X_hold, seed=seed)
    return metrics(y_hold, p)


def noise_test(X_dev, y_dev, X_hold, y_hold):
    rows = []
    n = len(y_dev)
    for rate in NOISE_RATES:
        for run in range(NOISE_RUNS):
            rng = np.random.default_rng(C.SEED + run)
            y_noisy = y_dev.copy()
            k = int(round(rate * n))
            if k:
                idx = rng.choice(n, size=k, replace=False)
                y_noisy[idx] = 1 - y_noisy[idx]
            m = holdout_score(X_dev, y_noisy, X_hold, y_hold)
            rows.append({"rate": rate, "run": run, "flipped": k,
                         "roc_auc": m["roc_auc"], "accuracy": m["accuracy"]})
    runs = pd.DataFrame(rows)
    table = runs.groupby("rate").agg(flipped=("flipped", "first"),
                                     auc_mean=("roc_auc", "mean"), auc_sd=("roc_auc", "std"),
                                     acc_mean=("accuracy", "mean"), acc_sd=("accuracy", "std"))
    return runs, table.reset_index()


def main():
    C.set_seeds()
    X_dev, y_dev, X_hold, y_hold, dev_ids, _ = load_split()

    chk = basic_checks(X_dev, y_dev, dev_ids)
    print("Duplicate rows (development):", chk["duplicate_rows"] or "none")
    print("Impossible values:", chk["impossible_values"] or "none")
    print("Class medians (development):")
    print(chk["class_medians"].round(2).to_string())

    prob = oof_recorded_class_prob(X_dev, y_dev)
    audit = pd.DataFrame({"SUBJECT_ID": dev_ids, "recorded_y": y_dev,
                          "mean_oof_prob_recorded_class": prob})
    audit.to_csv(C.TABLES_DIR / "audit_oof_probs.csv", index=False)
    flagged = audit[audit["mean_oof_prob_recorded_class"] < FLAG_BELOW].sort_values("SUBJECT_ID")
    flagged.to_csv(C.TABLES_DIR / "audit_flagged_ids.csv", index=False)
    print(f"\nFlagged (mean OOF prob of recorded class < {FLAG_BELOW}): {len(flagged)}")
    print(flagged.round(3).to_string(index=False))
    print("A flag is not proof of a wrong label.")

    keep = ~np.isin(dev_ids, flagged["SUBJECT_ID"])
    base = holdout_score(X_dev, y_dev, X_hold, y_hold)
    rem = holdout_score(X_dev[keep].reset_index(drop=True), y_dev[keep], X_hold, y_hold)
    comp = pd.DataFrame([{"run": "baseline (all 279)", **base},
                         {"run": f"without {len(flagged)} flagged ({keep.sum()})", **rem}])
    comp.to_csv(C.TABLES_DIR / "audit_removal.csv", index=False)
    print("\nRemoval test, XGBoost seed 42, hold-out:")
    print(comp.round(3).to_string(index=False))

    runs, table = noise_test(X_dev, y_dev, X_hold, y_hold)
    runs.to_csv(C.TABLES_DIR / "noise_runs.csv", index=False)
    table.to_csv(C.TABLES_DIR / "table5_noise.csv", index=False)
    print("\nLabel-noise test (10 runs per rate, clean hold-out labels):")
    print(table.round(3).to_string(index=False))

    fig, ax = plt.subplots(figsize=(6, 4))
    x = table["rate"] * 100
    ax.errorbar(x, table["auc_mean"], yerr=table["auc_sd"], marker="o", capsize=3, label="ROC-AUC")
    ax.errorbar(x, table["acc_mean"], yerr=table["acc_sd"], marker="s", capsize=3, label="Accuracy")
    ax.set_xlabel("Development labels flipped (%)")
    ax.set_ylabel("Hold-out score")
    ax.set_title("XGBoost under label noise (mean ± SD, 10 runs)")
    ax.legend()
    fig.text(0.5, 0.005, C.DISCLAIMER, ha="center", fontsize=8, color="gray")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(C.FIGURES_DIR / "fig5_noise.png", dpi=150)
    print(C.DISCLAIMER)


if __name__ == "__main__":
    main()
