import json
import pandas as pd
from src import config as C


def test_relaxed_is_looser_than_paper():
    t = pd.read_csv(C.TABLES_DIR / "relaxed_mode.csv")
    paper = t[t["mode"].str.startswith("paper")]
    relaxed = t[t["mode"].str.startswith("relaxed")]
    assert relaxed["s_max"].iloc[0] > paper["s_max"].iloc[0]
    assert (relaxed["deferred"].values <= paper["deferred"].values).all()
    thr = json.loads((C.MODELS_DIR / "thresholds_relaxed.json").read_text())
    assert thr["percentile"] == 95
