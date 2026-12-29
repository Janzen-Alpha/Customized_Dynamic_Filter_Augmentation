import numpy as np
from scipy.interpolate import interp1d


class InterpolationAugmenter:
    def __init__(self, R=10):
        self.R = R

    def __call__(self, X, rng):
        W, L = X.shape
        R = self.R
        grid = np.arange(L, dtype=float)
        dense = np.linspace(0, L - 1, num=L * R - R + 1)
        out = np.empty_like(X)
        for i in range(W):
            f = interp1d(grid, X[i], kind="cubic", fill_value="extrapolate")
            k = rng.integers(1, R, size=L)
            pos = np.minimum(np.arange(L) * R + k, len(dense) - 1)
            out[i] = f(dense[pos])
        return out


def abi_augment(X, rng, R=10):
    return InterpolationAugmenter(R)(X, rng)
