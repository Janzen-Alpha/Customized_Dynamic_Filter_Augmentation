import numpy as np

from augment import apply_augmentation
from generative import JointGaussianGenerator
from models import KNNForecaster

W = 100
L = 15
HORIZON = 100
K = 5


def iter_origins(y, w=W, lookback=L, horizon=HORIZON):
    n = len(y)
    for t in range(n - horizon, n):
        idx = np.arange(t - w, t)
        X = np.stack([y[j - lookback:j] for j in idx]).astype(float)
        target = y[idx].astype(float)
        xq = y[t - lookback:t].astype(float)
        yield t, X, target, xq


def rolling_forecast(y, method="base", filter_id="f", W_=W, L_=L, horizon=HORIZON, k=K, seed=0):
    y = np.asarray(y, dtype=float)
    rng = np.random.default_rng(seed)
    gen = JointGaussianGenerator()
    model = KNNForecaster(k)
    preds, trues = [], []
    for t, X, target, xq in iter_origins(y, W_, L_, horizon):
        xa, ya, xqa = apply_augmentation(method, X, target, xq, rng, filter_id, gen)
        preds.append(model.predict(xa, ya, xqa))
        trues.append(float(y[t]))
    return np.array(preds), np.array(trues)
