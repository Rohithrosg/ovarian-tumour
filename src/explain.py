"""SHAP explanations for the single XGBoost model. Research prototype. Not a medical diagnosis."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src import config as C
from src.data import load_clean, load_split
from src.evaluate import METRICS, cv_splits, fit_predict, metrics
from src.models import load_model


def shap_values(model, X):
    explainer = shap.TreeExplainer(model)       # log-odds (raw margin) units
    return explainer, explainer(X)


def neu_check(X_dev, y_dev):
    """Missing NEU by class (all 349) and XGBoost 5x5 CV with and without NEU."""
    df = load_clean()
    miss = df.groupby(C.LABEL_COL)["NEU"].apply(lambda s: s.isna().mean() * 100)
    miss = pd.DataFrame({"class": ["benign", "malignant"], "NEU_missing_pct": miss.values})
    rows = []
    for label, X in (("with NEU", X_dev), ("without NEU", X_dev.drop(columns=["NEU"]))):
        folds = []
        for tr, te in cv_splits(y_dev):
            _, p = fit_predict("XGBoost", X.iloc[tr], y_dev[tr], X.iloc[te])
            folds.append(metrics(y_dev[te], p))
        f = pd.DataFrame(folds)
        rows.append({"features": label, **{f"{k}_mean": f[k].mean() for k in METRICS},
                     **{f"{k}_sd": f[k].std(ddof=1) for k in METRICS}})
    return miss, pd.DataFrame(rows)


def main():
    C.set_seeds()
    X_dev, y_dev, X_hold, y_hold, _, hold_ids = load_split()
    model = load_model("XGBoost")
    _, sv = shap_values(model, X_hold)

    # mean |SHAP| ranking
    rank = pd.DataFrame({"feature": X_hold.columns,
                         "mean_abs_shap": np.abs(sv.values).mean(axis=0)})
    rank = rank.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    rank.to_csv(C.TABLES_DIR / "shap_mean_abs.csv", index=False)
    print("Mean |SHAP| (log-odds), hold-out, top 10:")
    print(rank.head(10).round(3).to_string(index=False))

    # summary plot
    plt.figure()
    shap.summary_plot(sv.values, X_hold, show=False, max_display=15)
    plt.title("SHAP summary, XGBoost, hold-out (log-odds)")
    plt.figtext(0.5, 0.005, C.DISCLAIMER, ha="center", fontsize=8, color="gray")
    plt.tight_layout(rect=(0, 0.03, 1, 1))
    plt.savefig(C.FIGURES_DIR / "fig3_shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close("all")

    # waterfall: correctly predicted malignant patient with the lowest SUBJECT_ID
    p = model.predict_proba(X_hold)[:, 1]
    ok = np.where((y_hold == 1) & (p >= 0.5))[0]
    i = ok[np.argmin(hold_ids[ok])]
    plt.figure()
    shap.plots.waterfall(sv[i], max_display=12, show=False)
    plt.title(f"SUBJECT_ID {hold_ids[i]}: malignant, p = {p[i]:.3f}")
    plt.figtext(0.5, 0.005, C.DISCLAIMER, ha="center", fontsize=8, color="gray")
    plt.savefig(C.FIGURES_DIR / "fig4_shap_waterfall.png", dpi=150, bbox_inches="tight")
    plt.close("all")
    print(f"\nWaterfall patient: SUBJECT_ID {hold_ids[i]}, p = {p[i]:.3f}")

    # NEU check
    miss, abl = neu_check(X_dev, y_dev)
    miss.to_csv(C.TABLES_DIR / "neu_missing.csv", index=False)
    abl.to_csv(C.TABLES_DIR / "neu_ablation_cv.csv", index=False)
    print("\nNEU missing by class (all 349 patients, %):")
    print(miss.round(1).to_string(index=False))
    print("\nXGBoost 5x5 CV with and without NEU (development set):")
    show = pd.DataFrame({"features": abl["features"]})
    for k in METRICS:
        show[k] = [f"{m:.3f} ± {s:.3f}" for m, s in zip(abl[f"{k}_mean"], abl[f"{k}_sd"])]
    print(show.to_string(index=False))

    # how missingness shows up in SHAP (for the report)
    for feat in ["NEU", "HE4"]:
        j = list(X_hold.columns).index(feat)
        na = X_hold[feat].isna().to_numpy()
        if na.any():
            print(f"{feat}: missing in {na.sum()} hold-out patients, mean SHAP when missing "
                  f"{sv.values[na, j].mean():+.3f}, when present {sv.values[~na, j].mean():+.3f}")
    print(C.DISCLAIMER)


if __name__ == "__main__":
    main()
