import numpy as np
from .constants import K_NEIGHBORS, L_GRID, K_GRID, ALPHA

def knn_next(Xtr, ytr, q, k=K_NEIGHBORS):
    # Fit on the (possibly augmented) library windows, predict the next point
    # of the query window.  Distance-weighted mean of the k nearest windows.
    from sklearn.neighbors import KNeighborsRegressor
    model = KNeighborsRegressor(n_neighbors=k, weights='distance')
    model.fit(Xtr, ytr)
    return float(model.predict(np.asarray(q)[None, :])[0])

def knn_direct(hist, H, L, k, aug=None):
    # Library windows hist[t-L:t] with their following H points; predict with
    # the mean of the k nearest neighbours.  aug=(phi, alpha) augments first.
    n = len(hist)
    X = [hist[t - L:t] for t in range(L, n - H + 1)]
    T = [hist[t:t + H] for t in range(L, n - H + 1)]
    if not X:
        return np.full(H, hist[-1])
    X, T = np.array(X, float), np.array(T, float)
    if aug is not None:
        from .redistribution import perturb
        X = perturb(X, aug[0], aug[1])
    q = np.asarray(hist, float)[-L:]
    d = np.sqrt(((X - q) ** 2).sum(axis=1))
    return T[np.argsort(d)[:k]].mean(axis=0)

def tune_knn(train, H, use_cdfa):
    # Pick (L, k) on the tail of train only: hold out the last h points, take
    # the pair with the smallest backtest MAE.
    from .constants import ALPHA
    from .weights import corr_cdfa_weights
    n = len(train)
    best = (np.inf, None, None)
    for L in L_GRID:
        if L > n - H:
            continue
        h = min(min(H, max(2, n - 10)), max(2, (n - L) // 2))
        if h < 2:
            continue
        hist, true = train[:-h], train[-h:]
        if L > len(hist) - 3 or len(hist) - L - h + 1 < 1:
            continue
        aug = (corr_cdfa_weights(hist, L), ALPHA) if use_cdfa else None
        for k in K_GRID:
            if k > len(hist) - L:
                continue
            mae = np.abs(knn_direct(hist, h, L, k, aug) - true).mean()
            if mae < best[0] - 1e-12:
                best = (mae, L, k)
    return best[1], best[2]
