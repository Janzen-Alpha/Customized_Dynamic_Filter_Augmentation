import time
from pathlib import Path
import pandas as pd

from cfa import FILTERS
from datasets import DATASETS, HERE
from augment import TABLE6_METHODS, DETERMINISTIC
from tasks import parallel_map


def run(out_dir=None, workers=6):
    t0 = time.time()
    W, L, H, K = 100, 15, 100, 5
    fjobs = [(ds, "base" if f == "z" else "cfa", f, 0, W, L, H, K) for ds in DATASETS for f in FILTERS]
    fres = parallel_map(fjobs, workers)

    ajobs = [(ds, "abi", "z", s, W, L, H, K) for ds in DATASETS for s in range(10)]
    ares = parallel_map(ajobs, workers)

    ejobs = []
    for m in TABLE6_METHODS:
        if m in ("base", "abi", "cfa"):
            continue
        for ds in DATASETS:
            for s in (range(10) if m not in DETERMINISTIC else [0]):
                ejobs.append((ds, m, "f", s, W, L, H, K))
    eres = parallel_map(ejobs, workers)

    from tables import build_outputs

    files, md, t4 = build_outputs(fres, ares, eres)
    out = Path(out_dir) if out_dir else HERE / "outputs"
    for rel, (df, idx) in files.items():
        p = out / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(p, index=idx)
    for rel in ("manuscript/tables.md", "revised_tables.md"):
        p = out / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(md, encoding="utf-8")

    wide = pd.read_csv(out / "table_baseline_comparison.csv", index_col=0)
    lines = [
        "CFA KNN replication (%s)" % time.strftime("%Y-%m-%d %H:%M:%S"),
        "protocol: W=100, L=15, test=100, k=5 distance-weighted KNN, train-only min-max, no rounding, no clipping",
        "CFA: per-window Eq.(1), synthetic copy added and original kept; selected filter F",
        "seeds: stochastic baselines and ABI use 10 seeds (0-9); Base and CFA are deterministic",
        "manuscript tables scale MSE/MAE/RMSE by 10^3",
        "table6 mean MSE improvement (%):",
        ", ".join(f"{i}={r:.2f}" for i, r in wide["Mean"].items()),
        "",
        t4.to_string(index=False),
        "",
        "elapsed_sec: %.1f" % (time.time() - t0),
    ]
    text = "\n".join(lines)
    (out / "log.txt").write_text(text, encoding="utf-8")
    print(text)
    return text
