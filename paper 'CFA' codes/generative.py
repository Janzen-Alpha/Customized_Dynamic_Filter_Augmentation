import numpy as np
from sklearn.covariance import LedoitWolf


class JointGaussianGenerator:
    def __init__(self, count=None):
        self.count = count

    def sample(self, X, target, rng):
        joint = np.column_stack([X, target])
        est = LedoitWolf().fit(joint)
        n = X.shape[0] if self.count is None else self.count
        s = rng.multivariate_normal(est.location_, est.covariance_, size=n)
        return s[:, :-1], s[:, -1]


def noise_sigma(X, ratio=0.05):
    return np.abs(np.diff(X, axis=1)).mean() * ratio
