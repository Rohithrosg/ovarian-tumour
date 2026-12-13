"""Central settings. Research prototype. Not a medical diagnosis."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_FILE = ROOT / "data" / "raw" / "Supplementary data 1.xlsx"
RAW_SHEET = "All Raw Data"
PROCESSED_DIR = ROOT / "data" / "processed"
CLEAN_CSV = PROCESSED_DIR / "clean.csv"
SPLIT_JSON = PROCESSED_DIR / "split.json"
MODELS_DIR = ROOT / "models"
TABLES_DIR = ROOT / "results" / "tables"
FIGURES_DIR = ROOT / "results" / "figures"

SEED = 42
ID_COL = "SUBJECT_ID"
RAW_LABEL_COL = "TYPE"      # raw: 0 = cancer, 1 = benign
LABEL_COL = "y"             # y = 1 - TYPE, 1 = malignant
DROP_COLS = ["CA72-4"]
TEST_SIZE = 0.2

DISCLAIMER = "Research prototype. Not a medical diagnosis."


def set_seeds(seed: int = SEED) -> None:
    import os
    import random
    import numpy as np
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except ImportError:
        pass
