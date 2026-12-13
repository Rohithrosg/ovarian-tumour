"""Load, clean and split the Lu et al. raw data. Research prototype. Not a medical diagnosis."""
import json
import re

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src import config as C

_CENSORED = re.compile(r"^([<>]=?)\s*([0-9]*\.?[0-9]+)$")


def _clean_value(v):
    """Return (numeric value or NaN, problem string or None)."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return np.nan, None
    if isinstance(v, (int, float, np.integer, np.floating)):
        return float(v), None
    s = str(v).strip()
    if s == "":
        return np.nan, None
    try:
        return float(s), None
    except ValueError:
        pass
    m = _CENSORED.match(s)
    if m:
        return float(m.group(2)), None
    return np.nan, s


def load_raw() -> pd.DataFrame:
    sheets = pd.read_excel(C.RAW_FILE, sheet_name=None)
    if C.RAW_SHEET not in sheets:
        raise ValueError(f"Sheet {C.RAW_SHEET!r} not found; sheets: {list(sheets)}")
    return sheets[C.RAW_SHEET]


def clean(raw: pd.DataFrame):
    """Return (clean dataframe with SUBJECT_ID, features, y), report dict."""
    df = raw.copy()
    df.columns = [str(c).strip() for c in df.columns]
    report = {"censored": {}, "other_non_numeric": {}}
    for col in df.columns:
        if col in (C.ID_COL,):
            continue
        out, cens, bad = [], 0, []
        for v in df[col]:
            val, problem = _clean_value(v)
            if problem is not None:
                bad.append(problem)
            elif isinstance(v, str) and _CENSORED.match(v.strip()):
                cens += 1
            out.append(val)
        df[col] = out
        if cens:
            report["censored"][col] = cens
        if bad:
            report["other_non_numeric"][col] = sorted(set(bad))
    df = df.drop(columns=[c for c in C.DROP_COLS if c in df.columns])
    if df[C.RAW_LABEL_COL].isna().any() or not set(df[C.RAW_LABEL_COL].unique()) <= {0, 1}:
        raise ValueError("TYPE must be 0 or 1 for every patient")
    df[C.LABEL_COL] = (1 - df[C.RAW_LABEL_COL]).astype(int)
    df = df.drop(columns=[C.RAW_LABEL_COL])
    df[C.ID_COL] = df[C.ID_COL].astype(int)
    return df, report


def feature_columns(df: pd.DataFrame) -> list:
    return [c for c in df.columns if c not in (C.ID_COL, C.LABEL_COL, C.RAW_LABEL_COL)]


def make_split(df: pd.DataFrame) -> dict:
    dev, hold = train_test_split(df, test_size=C.TEST_SIZE, stratify=df[C.LABEL_COL],
                                 random_state=C.SEED)
    return {"development": sorted(dev[C.ID_COL].tolist()),
            "holdout": sorted(hold[C.ID_COL].tolist())}


def load_clean() -> pd.DataFrame:
    return pd.read_csv(C.CLEAN_CSV)


def load_split():
    """Return (X_dev, y_dev, X_hold, y_hold, dev_ids, hold_ids) from saved files."""
    df = load_clean()
    split = json.loads(C.SPLIT_JSON.read_text())
    feats = feature_columns(df)
    dev = df[df[C.ID_COL].isin(split["development"])].sort_values(C.ID_COL)
    hold = df[df[C.ID_COL].isin(split["holdout"])].sort_values(C.ID_COL)
    return (dev[feats].reset_index(drop=True), dev[C.LABEL_COL].to_numpy(),
            hold[feats].reset_index(drop=True), hold[C.LABEL_COL].to_numpy(),
            dev[C.ID_COL].to_numpy(), hold[C.ID_COL].to_numpy())


def missing_report(df: pd.DataFrame) -> pd.DataFrame:
    feats = feature_columns(df)
    rep = pd.DataFrame({
        "overall": df[feats].isna().mean(),
        "benign": df.loc[df[C.LABEL_COL] == 0, feats].isna().mean(),
        "malignant": df.loc[df[C.LABEL_COL] == 1, feats].isna().mean(),
    })
    rep = rep[rep["overall"] > 0].sort_values("overall", ascending=False)
    return (rep * 100).round(1)


def main():
    sheets = pd.read_excel(C.RAW_FILE, sheet_name=None)
    print(f"Sheets in {C.RAW_FILE.name}: " +
          ", ".join(f"{k!r} {v.shape}" for k, v in sheets.items()))
    print(f"Using sheet: {C.RAW_SHEET!r}")
    df, rep = clean(load_raw())
    print("Censored values converted:", rep["censored"])
    print("Other non-numeric values (set to NaN):", rep["other_non_numeric"] or "none")
    C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.CLEAN_CSV, index=False)
    split = make_split(df)
    C.SPLIT_JSON.write_text(json.dumps(split, indent=1))
    y = df.set_index(C.ID_COL)[C.LABEL_COL]
    for k, ids in split.items():
        print(f"{k}: {len(ids)} patients, malignant {int(y[ids].sum())}, "
              f"benign {int((1 - y[ids]).sum())}")
    print(f"Features: {len(feature_columns(df))}")
    print("\nMissing values (% of patients), features with any missing:")
    print(missing_report(df).to_string())
    print("\n" + C.DISCLAIMER)


if __name__ == "__main__":
    main()
