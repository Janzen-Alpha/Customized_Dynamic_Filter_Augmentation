import numpy as np
import pandas as pd

from cfa import FILTERS
from datasets import DATASETS
from augment import TABLE6_METHODS, DETERMINISTIC

SELECTED = "f"
DS_LABEL = {"SPX": "S&P 500", "Exchange": "Exchange", "Traffic": "Traffic", "ETTh2": "ETTh2", "Weather": "Weather", "ETTm2": "ETTm2"}
LEGACY_LABEL = {
    
}
PAPER_LABEL = {
    
}
T6_HEAD = ["S&P", "Exch.", "Traf.", "ETTh2", "Weath.", "ETTm2"]


from evaluate import metrics as _err, dm_test as _dm


def _m3(v):
    return f"{v * 1000:.3f}"


def _md(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)] +
                     ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def build_outputs(fres, ares, eres):
    fmap = {(r["ds"], r["fid"]): (r["pred"], r["true"]) for r in fres}
    amap = {(r["ds"], r["seed"]): (r["pred"], r["true"]) for r in ares}
    emap = {(r["ds"], r["method"], r["seed"]): (r["pred"], r["true"]) for r in eres}

    krows = []
    for ds in DATASETS:
        p0, y0 = fmap[(ds, "z")]
        for f in FILTERS:
            p, y = (p0, y0) if f == "z" else fmap[(ds, f)]
            mse_v, mae_v, rmse_v = _err(p, y)
            st, pv = (np.nan, np.nan) if f == "z" else _dm(y0 - p0, y - p)
            krows.append(dict(dataset=ds, filter=f, mse=mse_v, mae=mae_v, rmse=rmse_v, dm_stat=st, dm_p=pv))
    knn = pd.DataFrame(krows)
    spx = knn[(knn.dataset == "SPX") & (knn["filter"] != "z")].sort_values(["mae", "mse"]).reset_index(drop=True)
    spx["rank"] = np.arange(1, len(spx) + 1)
    rank = spx[["rank", "filter", "mse", "mae", "rmse", "dm_p"]]

    arows = []
    for ds in DATASETS:
        for s in range(10):
            p, y = amap[(ds, s)]
            m, a, r = _err(p, y)
            arows.append(dict(dataset=ds, seed=s, mse=m, mae=a, rmse=r))
    abi = pd.DataFrame(arows)

    k = knn.set_index(["dataset", "filter"])
    ab = abi.groupby("dataset").agg(
        abi_mse=("mse", "mean"), abi_mse_sd=("mse", "std"),
        abi_mae=("mae", "mean"), abi_mae_sd=("mae", "std"), abi_rmse=("rmse", "mean"))
    t4_old, t4_ref = [], []
    for ds in DATASETS:
        z, c, a = k.loc[(ds, "z")], k.loc[(ds, SELECTED)], ab.loc[ds]
        t4_old.append(dict(
            dataset=ds, base_mse=z.mse, base_mse_sd=0.0, base_mae=z.mae, base_mae_sd=0.0,
            cfa_mse=c.mse, cfa_mse_sd=0.0, cfa_mae=c.mae, cfa_mae_sd=0.0,
            abi_mse=a.abi_mse, abi_mse_sd=a.abi_mse_sd, abi_mae=a.abi_mae, abi_mae_sd=a.abi_mae_sd,
            abi_rmse=a.abi_rmse,
            cfa_mse_impr_pct=100 * (1 - c.mse / z.mse), cfa_mae_impr_pct=100 * (1 - c.mae / z.mae),
            abi_mse_impr_pct=100 * (1 - a.abi_mse / z.mse), abi_mae_impr_pct=100 * (1 - a.abi_mae / z.mae),
            dm_p=c.dm_p))
        t4_ref.append(dict(
            dataset=ds, base_mse=z.mse, base_mae=z.mae, base_rmse=z.rmse,
            cfa_mse=c.mse, cfa_mae=c.mae, cfa_rmse=c.rmse,
            abi_mse=a.abi_mse, abi_mae=a.abi_mae, abi_mse_sd=a.abi_mse_sd, abi_mae_sd=a.abi_mae_sd,
            cfa_mse_impr_pct=100 * (1 - c.mse / z.mse), cfa_mae_impr_pct=100 * (1 - c.mae / z.mae),
            abi_mse_impr_pct=100 * (1 - a.abi_mse / z.mse), abi_mae_impr_pct=100 * (1 - a.abi_mae / z.mae),
            dm_p=c.dm_p))
    t4_old = pd.DataFrame(t4_old)
    t4_ref = pd.DataFrame(t4_ref)

    z_sp, f_sp = k.loc[("SPX", "z")], k.loc[("SPX", SELECTED)]
    t_knn_model = pd.DataFrame([dict(
        model="KNN", base_mse=z_sp.mse, base_mse_sd=0.0, cfa_mse=f_sp.mse, cfa_mse_sd=0.0,
        base_mae=z_sp.mae, base_mae_sd=0.0, cfa_mae=f_sp.mae, cfa_mae_sd=0.0,
        cfa_mse_impr_pct=100 * (1 - f_sp.mse / z_sp.mse),
        cfa_mae_impr_pct=100 * (1 - f_sp.mae / z_sp.mae))])

    brows = []
    raw_order = []
    for ds in DATASETS:
        p0, y0 = fmap[(ds, "z")]
        bm, ba, _ = _err(p0, y0)
        for m in raw_order:
            if m == "base":
                vals = [(p0, y0)]
            elif m == "abi":
                vals = [amap[(ds, s)] for s in range(10)]
            elif m == "cfa":
                vals = [fmap[(ds, SELECTED)]]
            else:
                vals = [emap[(ds, m, s)] for s in (range(10) if m not in DETERMINISTIC else [0])]
            ms = np.array([_err(p, y)[0] for p, y in vals])
            ma = np.array([_err(p, y)[1] for p, y in vals])
            brows.append(dict(dataset=ds, method=m, n_seeds=len(vals),
                              mse_mean=ms.mean(), mse_sd=ms.std(ddof=1) if len(ms) > 1 else 0.0,
                              mae_mean=ma.mean(), mae_sd=ma.std(ddof=1) if len(ma) > 1 else 0.0,
                              mse_impr_pct=100 * (1 - ms.mean() / bm), mae_impr_pct=100 * (1 - ma.mean() / ba),
                              base_mse=bm, base_mae=ba))
    bl = pd.DataFrame(brows)
    wide = bl.pivot(index="method", columns="dataset", values="mse_impr_pct").reindex(index=TABLE6_METHODS, columns=DATASETS)
    wide["Mean"] = wide.mean(axis=1)
    wide.index = [LEGACY_LABEL[i] for i in wide.index]
    wide.index.name = None

    pw = bl.pivot(index="method", columns="dataset", values="mse_impr_pct").reindex(index=TABLE6_METHODS, columns=DATASETS)
    pw["Mean"] = pw.mean(axis=1)
    pw.index = [PAPER_LABEL[i] for i in pw.index]
    mt6 = pd.DataFrame([[i] + [f"{v:.1f}" for v in row] for i, row in pw.iterrows()], columns=["Method"] + T6_HEAD + ["Mean"])

    s1 = knn.pivot(index="dataset", columns="filter", values="mse").reindex(index=DATASETS, columns=FILTERS)
    s1.index.name = "dataset"
    ms1 = pd.DataFrame([dict(Dataset=DS_LABEL[ds], Base=_m3(s1.loc[ds, "z"]), **{f.upper(): _m3(s1.loc[ds, f]) for f in FILTERS if f != "z"}) for ds in DATASETS])

    mt3 = pd.DataFrame([[int(r["rank"]), r["filter"].upper(), _m3(r.mse), _m3(r.mae), _m3(r.rmse), "<0.001" if r.dm_p < 0.001 else f"{r.dm_p:.3f}"] for _, r in rank.iterrows()], columns=["Rank", "Filter", "MSE", "MAE", "RMSE", "DM p"])
    mt4 = []
    for r in t4_ref.itertuples(index=False):
        mt4.append([DS_LABEL[r.dataset], "MSE", _m3(r.base_mse), _m3(r.cfa_mse), f"{r.abi_mse*1000:.3f} ± {r.abi_mse_sd*1000:.3f}", f"{r.cfa_mse_impr_pct:.1f}%", f"{r.abi_mse_impr_pct:.1f}%"])
        mt4.append([DS_LABEL[r.dataset], "MAE", _m3(r.base_mae), _m3(r.cfa_mae), f"{r.abi_mae*1000:.3f} ± {r.abi_mae_sd*1000:.3f}", f"{r.cfa_mae_impr_pct:.1f}%", f"{r.abi_mae_impr_pct:.1f}%"])
    mt4 = pd.DataFrame(mt4, columns=["Dataset", "Metric", "Base", "CFA (F)", "ABI", "CFA impr.", "ABI impr."])

    files = {
    }
    md = "\n\n".join([
    ]) + "\n"
    return files, md, t4_ref
