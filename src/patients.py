"""Patient space: one folder per patient with the uploaded raw files, the parsed test
records and the stored predictions. Research prototype. Not a medical diagnosis.

Layout (under PATIENT_DIR, default <project>/patient_data, override with env OVARIAN_PATIENT_DIR):
  P0001/profile.json        name, year of birth, notes, created
  P0001/uploads/<time>_<file>   the original file exactly as uploaded
  P0001/records.csv         one row per test record: record_id, uploaded_at, source_file, 48 features
  P0001/predictions.csv     one row per prediction: record_id, predicted_at, p, s, decision, ...
"""
from __future__ import annotations

import io
import json
import os
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src import config as C
from src.data import _clean_value

PATIENT_DIR = Path(os.environ.get("OVARIAN_PATIENT_DIR", C.ROOT / "patient_data"))
IGNORED_COLS = {C.ID_COL, C.RAW_LABEL_COL, C.LABEL_COL, "CA72-4"}
META_COLS = ["record_id", "uploaded_at", "source_file"]
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
_ID = re.compile(r"^P\d{4,}$")


class PatientError(ValueError):
    pass


MAX_FILES = 30          # uploaded files kept per patient; the oldest is dropped beyond this


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _safe_name(name: str) -> str:
    base = Path(name).name
    base = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._") or "upload"
    return base[:80]


def parse_upload(filename: str, content: bytes, features: list) -> tuple[pd.DataFrame, list]:
    """Read a CSV or Excel file of test results (one row per test, columns = feature names).
    Returns (records with exactly the feature columns, warnings). Raises PatientError."""
    if len(content) == 0:
        raise PatientError("The file is empty.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise PatientError("The file is larger than 5 MB.")
    ext = Path(filename).suffix.lower()
    try:
        if ext == ".csv":
            df = pd.read_csv(io.BytesIO(content), dtype=str)
        elif ext in (".xlsx", ".xls"):
            df = pd.read_excel(io.BytesIO(content), dtype=str)
        else:
            raise PatientError("Use a .csv or .xlsx file.")
    except PatientError:
        raise
    except Exception as e:  # noqa: BLE001 - report any parser problem to the user
        raise PatientError(f"Could not read the file: {e}") from None
    df.columns = [str(c).strip() for c in df.columns]
    df = df.dropna(how="all")
    if df.empty:
        raise PatientError("The file has no data rows.")
    known = [c for c in df.columns if c in features]
    unknown = [c for c in df.columns if c not in features and c not in IGNORED_COLS]
    if not known:
        raise PatientError("None of the columns match the 48 feature names "
                           "(for example HE4, CA125, Age). Download the template.")
    warnings = []
    if unknown:
        warnings.append(f"Ignored unknown columns: {', '.join(unknown)}")
    missing_cols = [f for f in features if f not in df.columns]
    if missing_cols:
        warnings.append(f"{len(missing_cols)} feature columns not in the file; "
                        f"they count as missing: {', '.join(missing_cols[:8])}"
                        + (" ..." if len(missing_cols) > 8 else ""))
    out = pd.DataFrame(index=range(len(df)), columns=features, dtype=float)
    bad = []
    for f in known:
        for i, v in enumerate(df[f].tolist()):
            val, problem = _clean_value(v)
            out.iat[i, features.index(f)] = val
            if problem is not None:
                bad.append(f"row {i + 1} {f}={problem!r}")
    if bad:
        warnings.append("Non-numeric values set to missing: " + "; ".join(bad[:10])
                        + (" ..." if len(bad) > 10 else ""))
    return out, warnings


def template_csv(features: list) -> str:
    return ",".join(features) + "\n"


class PatientStore:
    def __init__(self, root: Path | str | None = None):
        self.root = Path(root or os.environ.get("OVARIAN_PATIENT_DIR") or PATIENT_DIR)
        self.root.mkdir(parents=True, exist_ok=True)

    # -- patients -------------------------------------------------------------
    def _dir(self, pid: str) -> Path:
        if not _ID.match(pid or ""):
            raise PatientError(f"Bad patient id: {pid!r}")
        d = self.root / pid
        if not d.is_dir():
            raise PatientError(f"Patient {pid} not found")
        return d

    def create_patient(self, name: str, birth_year=None, notes: str = "", birth_date=None) -> str:
        name = (name or "").strip()
        if not name:
            raise PatientError("Enter a name or code for the patient.")
        if birth_year not in (None, ""):
            birth_year = int(birth_year)
            if not 1900 <= birth_year <= datetime.now().year:
                raise PatientError("Year of birth looks wrong.")
        else:
            birth_year = None
        if birth_date not in (None, ""):                 # a date (or ISO text) from the date picker
            bd = datetime.strptime(str(birth_date)[:10], "%Y-%m-%d")
            if not 1900 <= bd.year <= datetime.now().year or bd > datetime.now():
                raise PatientError("Date of birth looks wrong.")
            birth_date, birth_year = bd.strftime("%Y-%m-%d"), bd.year
        else:
            birth_date = None
        nums = [int(p.name[1:]) for p in self.root.iterdir() if _ID.match(p.name)]
        pid = f"P{(max(nums) + 1) if nums else 1:04d}"
        d = self.root / pid
        (d / "uploads").mkdir(parents=True)
        (d / "profile.json").write_text(json.dumps(
            {"id": pid, "name": name[:100], "birth_year": birth_year, "birth_date": birth_date, "notes": notes[:1000],
             "created": _now()}, indent=2))
        return pid

    def profile(self, pid: str) -> dict:
        return json.loads((self._dir(pid) / "profile.json").read_text())

    def list_patients(self) -> list:
        out = []
        for d in sorted(self.root.iterdir()):
            if _ID.match(d.name) and (d / "profile.json").exists():
                prof = json.loads((d / "profile.json").read_text())
                recs, preds = self.records(d.name), self.predictions(d.name)
                prof["records"] = len(recs)
                prof["uploads"] = len(self.uploads(d.name))
                prof["last_upload"] = str(recs["uploaded_at"].max()) if len(recs) else ""
                prof["last_result"] = str(preds["decision"].iloc[-1]) if len(preds) else ""
                prof["last_activity"] = max(
                    [prof["created"], prof["last_upload"]]
                    + ([str(preds["predicted_at"].iloc[-1])] if len(preds) else []))
                out.append(prof)
        return out

    # -- uploads and records ----------------------------------------------------
    def add_upload(self, pid: str, filename: str, content: bytes, features: list):
        """Store the original file in the patient's space and add its rows as records.
        Returns (new record ids, warnings)."""
        d = self._dir(pid)
        recs, warnings = parse_upload(filename, content, features)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        stored = f"{stamp}_{_safe_name(filename)}"
        (d / "uploads" / stored).write_bytes(content)
        existing = self.records(pid)
        start = (int(existing["record_id"].str[1:].astype(int).max()) + 1) if len(existing) else 1
        recs.insert(0, "source_file", stored)
        recs.insert(0, "uploaded_at", _now())
        recs.insert(0, "record_id", [f"R{start + i:03d}" for i in range(len(recs))])
        allrec = pd.concat([existing, recs], ignore_index=True) if len(existing) else recs
        files = list(dict.fromkeys(allrec["source_file"]))
        for old in files[:-MAX_FILES]:                     # keep the newest MAX_FILES files
            allrec = allrec[allrec["source_file"] != old]
            (d / "uploads" / old).unlink(missing_ok=True)
        allrec.to_csv(d / "records.csv", index=False)
        return recs["record_id"].tolist(), warnings

    def uploads(self, pid: str) -> list:
        d = self._dir(pid) / "uploads"
        return sorted(p.name for p in d.iterdir() if p.is_file())

    def upload_bytes(self, pid: str, stored_name: str) -> bytes:
        p = self._dir(pid) / "uploads" / Path(stored_name).name
        if not p.is_file():
            raise PatientError("File not found")
        return p.read_bytes()

    def records(self, pid: str) -> pd.DataFrame:
        f = self._dir(pid) / "records.csv"
        return pd.read_csv(f) if f.exists() else pd.DataFrame(columns=META_COLS)

    def record(self, pid: str, record_id: str) -> dict:
        r = self.records(pid)
        row = r[r["record_id"] == record_id]
        if row.empty:
            raise PatientError(f"Record {record_id} not found")
        return row.iloc[0].to_dict()

    # -- predictions ------------------------------------------------------------
    def save_prediction(self, pid: str, record_id: str, result: dict) -> None:
        self.record(pid, record_id)          # must exist
        f = self._dir(pid) / "predictions.csv"
        row = pd.DataFrame([{
            "record_id": record_id, "predicted_at": _now(),
            "decision": result["decision"], "p": round(result["p"], 4),
            "s": round(result["s"], 4), "tau": result["tau"], "s_max": round(result["s_max"], 4),
            "missing": ";".join(result.get("missing", [])),
        }])
        old = pd.read_csv(f) if f.exists() else None
        (pd.concat([old, row], ignore_index=True) if old is not None else row).to_csv(f, index=False)

    def save_report(self, pid: str, record_id: str, text: str) -> str:
        """Keep the report of one prediction so it can be opened later (Previous reports)."""
        d = self._dir(pid) / "reports"
        d.mkdir(exist_ok=True)
        name = f"{record_id}_{_now().replace(':', '').replace('-', '').replace(' ', '-')}.txt"
        (d / name).write_text(text, encoding="utf-8")
        return name

    def reports(self, pid: str) -> list:
        """Saved report file names, newest first."""
        d = self._dir(pid) / "reports"
        return sorted((f.name for f in d.glob("*.txt")), reverse=True) if d.exists() else []

    def report_text(self, pid: str, name: str) -> str:
        f = self._dir(pid) / "reports" / _safe_name(name)
        return f.read_text(encoding="utf-8") if f.exists() else ""

    def predictions(self, pid: str) -> pd.DataFrame:
        f = self._dir(pid) / "predictions.csv"
        return pd.read_csv(f) if f.exists() else pd.DataFrame(
            columns=["record_id", "predicted_at", "decision", "p", "s"])


def load_sample_patients(store: "PatientStore", features: list, per_class: int = 2) -> list:
    """Demo only: add real hold-out rows of the public dataset as sample patients (no invented data).
    Uses the first `per_class` benign and malignant hold-out patients. The label is NOT stored."""
    df = pd.read_csv(C.CLEAN_CSV)
    hold = set(json.loads(C.SPLIT_JSON.read_text())["holdout"])
    df = df[df["SUBJECT_ID"].isin(hold)].sort_values("SUBJECT_ID")
    have = {p["name"] for p in store.list_patients()}
    made = []
    for label in (0, 1):
        for _, row in df[df["y"] == label].head(per_class).iterrows():
            name = f"DEMO-{int(row['SUBJECT_ID'])}"
            if name in have:
                continue
            pid = store.create_patient(name, None, "Sample row from the public dataset (demo).")
            csv = ",".join(features) + "\n" + ",".join(
                "" if pd.isna(row[f]) else str(row[f]) for f in features) + "\n"
            store.add_upload(pid, f"{name}.csv", csv.encode(), features)
            made.append(pid)
    return made
