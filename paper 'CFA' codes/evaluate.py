import numpy as np
from scipy import stats

from protocol import rolling_forecast, W, L, HORIZON, K


def rolling_knn(y, mode="z", W=W, L=L, test_len=HORIZON, k=K, seed=0, abi=False):
    if abi:
        return rolling_forecast(y, "abi", "z", W, L, test_len, k, seed)
    method = "base" if mode == "z" else "cfa"
    return rolling_forecast(y, method, mode, W, L, test_len, k, seed)


def metrics(true, pred):
    err = np.asarray(pred) - np.asarray(true)
    return float(np.mean(err ** 2)), float(np.mean(np.abs(err))), float(np.sqrt(np.mean(err ** 2)))


def dm_test(e0, e1):
    d = np.asarray(e0) ** 2 - np.asarray(e1) ** 2
    n = len(d)
    dbar = d.mean()
    dc = d - dbar
    var = (np.dot(dc, dc) + 2 * np.dot(dc[1:], dc[:-1])) / n
    if var <= 0:
        return float("nan"), float("nan")
    stat = dbar / np.sqrt(var / n)
    return float(stat), float(2 * (1 - stats.norm.cdf(abs(stat))))
