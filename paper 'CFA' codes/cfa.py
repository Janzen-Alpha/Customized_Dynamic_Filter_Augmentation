import numpy as np

FILTERS = ["z", "a", "b", "c", "d", "e", "f"]

_RULES = {
    "a": lambda u: 1.0 / (1.0 + np.exp(-20.0 * (u - 0.5))),
    "b": lambda u: u,
    "c": lambda u: u ** 2,
    "d": lambda u: 1.0 - 0.5 * u,
    "e": lambda u: 0.5 + 0.5 * u,
    "f": lambda u: 1.0 - (1.0 - u) ** 5,
}


def weights(mode, T):
    m = str(mode).lower()
    if m not in _RULES:
        return np.ones(T, dtype=float)
    return _RULES[m](np.arange(T, dtype=float) / T)


def operator_matrix(alpha):
    a = np.asarray(alpha, dtype=float)
    e = np.zeros(a.size, dtype=float)
    e[0] = 1.0
    return np.diag(a) + np.outer(1.0 - a, e)


def inverse_operator(alpha):
    a = np.asarray(alpha, dtype=float)
    if np.any(a[1:] <= 0):
        raise ValueError("non-invertible positions")
    b = np.zeros((a.size, a.size), dtype=float)
    b[0, 0] = 1.0
    ix = np.arange(1, a.size)
    inv = 1.0 / a[1:]
    b[ix, 0] = 1.0 - inv
    b[ix, ix] = inv
    return b


def augment(X, mode):
    X = np.asarray(X, dtype=float)
    m = str(mode).lower()
    if m == "z":
        return X.copy()
    w = weights(m, X.shape[-1])
    if X.ndim == 1:
        return X[0] + w * (X - X[0])
    anchor = X[:, 0][:, None]
    return anchor + w[None, :] * (X - anchor)
