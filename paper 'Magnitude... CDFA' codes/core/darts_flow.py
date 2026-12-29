import os
import numpy as np
import pandas as pd
from .weights import corr_cdfa_weights
from .constants import ALPHA
from .dataset import DART_NAMES, SPLIT, load_darts
from .learners import knn_direct, tune_knn
from .lstm import run_lstm
from .paper_ref import OURS, PAPER, PAPER_COLS, PAPER_AM, PAPER_GM, save_xlsx

def collect():
    # Run the 8:2 split on every Darts dataset and collect the raw MAE.
    rows = []
    for name in DART_NAMES:
        y = load_darts(name)
        k = int(len(y) * SPLIT)
        train, test = y[:k], y[k:]
        r = {"Dataset": name}
        for tag, flag in [("KNN", False), ("CDFA+KNN", True)]:
            L, kk = tune_knn(train, len(test), flag)
            if L is None:
                L, kk = 2, 1
            aug = (corr_cdfa_weights(train, L), ALPHA) if flag else None
            r[tag] = float(np.abs(knn_direct(train, len(test), L, kk, aug)
                                  - test).mean())
        for tag, flag in [("LSTM", False), ("CDFA+LSTM", True)]:
            r[tag] = run_lstm(train, test, flag)
        r["NAIVE"] = float(np.abs(test - train[-1]).mean())
        rows.append(r)
        print(f"{name:<22} KNN={r['KNN']:.4f} CDFA+KNN={r['CDFA+KNN']:.4f} "
              f"LSTM={r['LSTM']:.4f} CDFA+LSTM={r['CDFA+LSTM']:.4f} "
              f"NAIVE={r['NAIVE']:.4f}")
    return pd.DataFrame(rows)

def scaled_rows(df):
    # Mean and geometric mean of MAE/NAIVE across datasets.
    sc = {c: (df[c] / df["NAIVE"]) for c in OURS}
    am = [float(np.mean(sc[c])) for c in OURS]
    gm = [float(np.exp(np.mean(np.log(sc[c])))) for c in OURS]
    return am, gm

def print_table(df, am, gm):
    w = 36
    PW = 13
    head = "Dataset".ljust(w) + "".join(c.rjust(12) for c in OURS) + "NAIVE".rjust(12)
    head += "  ||" + "".join(c.rjust(PW) for c in PAPER_COLS)
    print("\n" + "=" * len(head))
    print("MAE  (8:2 direct / only train once ; no TW)".center(len(head)))
    print("=" * len(head))
    print(head)
    print("-" * len(head))
    for _, r in df.iterrows():
        line = str(r["Dataset"]).ljust(w)
        line += "".join(f"{r[c]:12.4f}" for c in OURS) + f"{r['NAIVE']:12.4f}"
        line += "  ||" + "".join(f"{v:>{PW}.2f}" for v in PAPER[r["Dataset"]])
        print(line)
    print("-" * len(head))
    for label, vals in [("Scaled MAE (Arithmetic Mean)", am),
                        ("Scaled MAE (Geometric Mean)", gm)]:
        line = label.ljust(w) + "".join(f"{v:12.4f}" for v in vals) + f"{1.0:12.4f}"
        line += "  ||" + "".join(f"{v:>{PW}.4f}" for v in
                                 (PAPER_AM if "Arith" in label else PAPER_GM))
        print(line)
    print("-" * len(head))
    verdict = ["√" if am[1] < am[0] else "×", "", "√" if am[3] < am[2] else "×", ""]
    print("is CDFA better than without CDFA?".ljust(w)
          + "".join(v.rjust(12) for v in verdict))
    print("=" * len(head))

def run(out_dir='outputs'):
    # Entry point used by main.py.
    os.makedirs(out_dir, exist_ok=True)
    df = collect()
    am, gm = scaled_rows(df)
    print_table(df, am, gm)

    out = df.copy()
    for c in OURS + ["NAIVE"]:
        out[c + "_scaled"] = out[c] / out["NAIVE"]
    out.to_csv(os.path.join(out_dir, "knn_lstm_cdfa_mae_table.csv"),
               index=False)
    try:
        save_xlsx(df, am, gm, os.path.join(out_dir,
                                           "knn_lstm_cdfa_mae_table.xlsx"))
        print("\nsaved: knn_lstm_cdfa_mae_table.csv / .xlsx")
    except Exception as e:
        print("\nxlsx skipped:", e)
    return df
