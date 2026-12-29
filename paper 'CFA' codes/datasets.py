from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
_CANDS = [HERE / "data", HERE.parent / "-" / "data", HERE / "Datasets", HERE.parent / "Datasets"]
DATA_DIR = next((p for p in _CANDS if (p / "SPX.csv").exists()), HERE / "data")
DATASETS = ["SPX", "Exchange", "Traffic", "ETTh2", "Weather", "ETTm2"]
TEST_LEN = 100


def load_series(name):
    df = pd.read_csv(DATA_DIR / (str(name) + ".csv"))
    return df["Close"].to_numpy(dtype=float)


def normalize(y, test_len=TEST_LEN):
    y = np.asarray(y, dtype=float)
    train = y[: len(y) - int(test_len)]
    lo, hi = float(train.min()), float(train.max())
    return (y - lo) / (hi - lo)
