"""Optional 'relaxed' deferral mode (extension, NOT in the paper).

Same rule as the paper but s_max is the 95th (not 90th) percentile of out-of-fold s, so fewer
cases are deferred. Chosen on development out-of-fold predictions only; hold-out scored once.
The paper rule stays the default. Research prototype. Not a medical diagnosis.
"""
import json

import numpy as np
import pandas as pd

from src import config as C
from src.data import load_split
from src.evaluate import metrics
from src.uncertainty import (choose_thresholds, fit_ensemble, oof_predictions,
                             predict_ensemble, retained_mask)

PERCENTILES = {"paper (90th)": 90, "relaxed (95th)": 95}


def main():
    C.set_seeds()
    X_dev, y_dev, X_hold, y_hold, _, _ = load_split()
    p_oof, s_oof = oof_predictions(X_dev, y_dev)
    tau, _, _ = choose_thresholds(y_dev, p_oof, s_oof)
    p, s = predict_ensemble(fit_ensemble(X_dev, y_dev), X_hold)
    rows, relaxed = [], {}
    for name, q in PERCENTILES.items():
        s_max = float(np.percentile(s_oof, q))
        for set_name, yy, pp, ss in [("dev OOF", y_dev, p_oof, s_oof), ("hold-out", y_hold, p, s)]:
            keep = retained_mask(pp, ss, tau, s_max)
            m = metrics(yy[keep], pp[keep])
            rows.append({"mode": name, "set": set_name, "tau": tau, "s_max": s_max,
                         "n": len(yy), "deferred": int((~keep).sum()),
                         "deferred_pct": round(100 * (~keep).mean(), 1),
                         "accuracy_retained": m["accuracy"], "recall_retained": m["recall"],
                         "specificity_retained": m["specificity"],
                         "errors_retained": int(((pp[keep] >= .5) != yy[keep]).sum())})
        if q == 95:
            relaxed = {"tau": tau, "s_max_relaxed": s_max, "percentile": 95,
                       "source": "out-of-fold development predictions (5-fold)"}
    out = pd.DataFrame(rows)
    out.to_csv(C.TABLES_DIR / "relaxed_mode.csv", index=False)
    (C.MODELS_DIR / "thresholds_relaxed.json").write_text(json.dumps(relaxed, indent=2))
    print(out.round(3).to_string(index=False))
    print(C.DISCLAIMER)


if __name__ == "__main__":
    main()
