import numpy as np
from .constants import ALPHA, JITTER_SIGMA, NOISE_SIGMA

def perturb(X, phi, alpha=ALPHA):
    # Split alpha * phi_i * d_i in half between the two points the increment
    # joins.  Window length is untouched, the endpoints hardly move.
    X = np.asarray(X, float)
    if X.ndim == 1:
        X = X[None, :]
    m = min(len(phi), X.shape[1] - 1)
    if m <= 0:
        return X.copy()
    d = np.diff(X, axis=1)                   # d_i
    a = np.zeros_like(X)
    a[:, :m] = d[:, :m] * np.asarray(phi[:m]) * alpha   # alpha * phi_i * d_i
    adj = 0.5 * a                            # half goes to point i ...
    adj[:, 1:] += 0.5 * a[:, :-1]            # ... and half to point i+1
    return X + adj

def jitter(X, sigma, rng):
    # White noise scaled by the average size of the increments.
    X = np.asarray(X, float)
    sd = np.abs(np.diff(X, axis=1)).mean() * sigma
    return X + rng.normal(0, sd, X.shape)

def scaled_noise(X, sigma, rng):
    # White noise scaled by each window's own standard deviation.
    X = np.asarray(X, float)
    sd = X.std(axis=1, keepdims=True)
    return X + rng.normal(0, 1, X.shape) * sd * sigma

def augment(X, method, phi=None, rng=None):
    # One entry point so the evaluation loop does not care which method runs.
    if method == 'baseline':
        return X
    if method == 'jitter':
        return jitter(X, JITTER_SIGMA, rng)
    if method == 'scaled_noise':
        return scaled_noise(X, NOISE_SIGMA, rng)
    return perturb(X, phi)                   # cdfa / preset_b / ccf

class RedistributionRule:
    def __init__(self, alpha=ALPHA):
        self.alpha = alpha

    def __call__(self, X, phi):
        return perturb(X, phi, self.alpha)

def rule_for(method):
    return RedistributionRule(ALPHA)
