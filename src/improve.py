"""Accuracy improvement experiment (NOT part of the paper). Research prototype. Not a medical diagnosis.

Honest protocol:
1. Every candidate is scored with the same 5x5 repeated stratified CV on the 279-patient
   development set. Any tuning happens INSIDE each training fold (nested), never on the hold-out.
2. One model is chosen by a rule fixed before looking at the hold-out: highest mean CV ROC-AUC,
   then highest mean CV accuracy.
3. Only the chosen model (and the paper XGBoost baseline) is then scored once on the 70-patient
   hold-out set.
"""
import json

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import (ExtraTreesClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier, StackingClassifier)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src import config as C
from src.data import load_split
from src.evaluate import METRICS, bootstrap_ci, cv_splits, metrics
from src.models import make_model

S = C.SEED


def _xgb(**kw):
    base = dict(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
                colsample_bytree=0.8, random_state=S, eval_metric="logloss", n_jobs=1)
    base.update(kw)
    return XGBClassifier(**base)


def _prep(clf):
    return Pipeline([("impute", SimpleImputer(strategy="median")), ("clf", clf)])


class TunedXGB(BaseEstimator, ClassifierMixin):
    """XGBoost whose settings are chosen by 3-fold CV inside the training data it is given."""

    GRID = {"max_depth": [2, 3, 4], "learning_rate": [0.03, 0.05, 0.1],
            "n_estimators": [200, 400], "min_child_weight": [1, 3]}

    def fit(self, X, y):
        gs = GridSearchCV(_xgb(), self.GRID, scoring="roc_auc", n_jobs=-1,
                          cv=StratifiedKFold(3, shuffle=True, random_state=S))
        gs.fit(X, y)
        self.best_params_ = gs.best_params_
        self.model_ = gs.best_estimator_
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)


class TopKXGB(BaseEstimator, ClassifierMixin):
    """Keep the k features with the highest XGBoost gain (ranked on the training data only)."""

    def __init__(self, k=20):
        self.k = k

    def fit(self, X, y):
        ranker = _xgb().fit(X, y)
        gain = ranker.get_booster().get_score(importance_type="gain")
        order = sorted(X.columns, key=lambda c: -gain.get(c, 0.0))
        self.cols_ = order[: self.k]
        self.model_ = _xgb().fit(X[self.cols_], y)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X[self.cols_])


class SoftVote(BaseEstimator, ClassifierMixin):
    """Average of the paper's XGBoost and Random Forest probabilities."""

    def fit(self, X, y):
        self.models_ = [make_model("XGBoost").fit(X, y), make_model("RF").fit(X, y)]
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        return np.mean([m.predict_proba(X) for m in self.models_], axis=0)


def candidates():
    return {
        "XGBoost (paper)": make_model("XGBoost"),
        "XGBoost tuned (nested)": TunedXGB(),
        "XGBoost top-20 features": TopKXGB(20),
        "XGBoost + RF average": SoftVote(),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            class_weight="balanced", random_state=S),
        "ExtraTrees": _prep(ExtraTreesClassifier(
            n_estimators=500, class_weight="balanced", random_state=S, n_jobs=-1)),
        "Stacking (XGB, RF, ET, LR)": StackingClassifier(
            estimators=[
                ("xgb", _xgb()),
                ("rf", _prep(RandomForestClassifier(500, class_weight="balanced",
                                                    random_state=S, n_jobs=-1))),
                ("et", _prep(ExtraTreesClassifier(500, class_weight="balanced",
                                                  random_state=S, n_jobs=-1))),
                ("lr", Pipeline([("impute", SimpleImputer(strategy="median")),
                                 ("scale", StandardScaler()),
                                 ("clf", LogisticRegression(max_iter=2000,
                                                            class_weight="balanced"))]))],
            final_estimator=LogisticRegression(max_iter=2000),
            cv=StratifiedKFold(5, shuffle=True, random_state=S), stack_method="predict_proba"),
    }


def main():
    C.set_seeds()
    X_dev, y_dev, X_hold, y_hold, _, _ = load_split()
    C.TABLES_DIR.mkdir(parents=True, exist_ok=True)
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
    cv.to_csv(C.TABLES_DIR / "improve_cv_folds.csv", index=False)
    summ = cv.groupby("model", sort=False)[METRICS].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ = summ.reset_index()
    summ.to_csv(C.TABLES_DIR / "improve_cv.csv", index=False)

    ranked = summ.sort_values(["roc_auc_mean", "accuracy_mean"], ascending=False)
    chosen = ranked.iloc[0]["model"]
    print(f"\nChosen by CV rule (AUC, then accuracy): {chosen}")

    out = []
    for name in dict.fromkeys(["XGBoost (paper)", chosen]):
        m = clone(candidates()[name]).fit(X_dev, y_dev)
        p = m.predict_proba(X_hold)[:, 1]
        r = metrics(y_hold, p)
        ci = bootstrap_ci(y_hold, p)
        pred = (p >= 0.5).astype(int)
        row = {"model": name,
               "TP": int(((pred == 1) & (y_hold == 1)).sum()),
               "FN": int(((pred == 0) & (y_hold == 1)).sum()),
               "FP": int(((pred == 1) & (y_hold == 0)).sum()),
               "TN": int(((pred == 0) & (y_hold == 0)).sum())}
        for k in METRICS:
            row[k], row[f"{k}_lo"], row[f"{k}_hi"] = r[k], *ci[k]
        if hasattr(m, "best_params_"):
            row["params"] = json.dumps(m.best_params_)
        out.append(row)
    hold = pd.DataFrame(out)
    hold.to_csv(C.TABLES_DIR / "improve_holdout.csv", index=False)
    print("\nHold-out (n=70, threshold 0.5), 95% bootstrap CI:")
    for _, r in hold.iterrows():
        print(f"{r['model']:30s} TP{r.TP} FN{r.FN} FP{r.FP} TN{r.TN}  "
              f"acc {r.accuracy:.3f} ({r.accuracy_lo:.3f}-{r.accuracy_hi:.3f})  "
              f"AUC {r.roc_auc:.3f} ({r.roc_auc_lo:.3f}-{r.roc_auc_hi:.3f})  "
              f"sens {r.recall:.3f} spec {r.specificity:.3f}")
    print(C.DISCLAIMER)


if __name__ == "__main__":
    main()
