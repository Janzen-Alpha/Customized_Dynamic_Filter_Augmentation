from concurrent.futures import ProcessPoolExecutor

from datasets import load_series, normalize
from protocol import rolling_forecast

_CACHE = {}


def _series(ds, horizon):
    key = (ds, horizon)
    if key not in _CACHE:
        _CACHE[key] = normalize(load_series(ds), horizon)
    return _CACHE[key]


def run_job(spec):
    ds, method, fid, seed, W, L, horizon, k = spec
    y = _series(ds, horizon)
    p, t = rolling_forecast(y, method, fid, W, L, horizon, k, seed)
    return dict(ds=ds, method=method, fid=fid, seed=seed, pred=p, true=t)


def parallel_map(jobs, workers=4):
    jobs = list(jobs)
    if workers <= 1:
        return [run_job(j) for j in jobs]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(run_job, jobs, chunksize=1))
