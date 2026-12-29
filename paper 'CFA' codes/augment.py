import numpy as np

from cfa import augment
from abi import abi_augment
from generative import JointGaussianGenerator, noise_sigma

TABLE6_METHODS = [
    "base", "noise_replace", "abi", "gauss_gen",
    "jitter_copy", "duplicate_copy", "cfa", "test_cfa",
]
DETERMINISTIC = {"base", "duplicate_copy", "cfa", "test_cfa"}


def _base(X, y, xq, rng, fid, gen):
    return X, y, xq


def _cfa(X, y, xq, rng, fid, gen):
    a = augment(X, fid)
    return np.concatenate([X, a], axis=0), np.concatenate([y, y], axis=0), xq


def _abi(X, y, xq, rng, fid, gen):
    return abi_augment(X, rng), y, xq


def _noise_replace(X, y, xq, rng, fid, gen):
    sd = noise_sigma(X)
    return X + rng.normal(0, sd, X.shape), y, xq


def _jitter_copy(X, y, xq, rng, fid, gen):
    sd = noise_sigma(X)
    return np.concatenate([X, X + rng.normal(0, sd, X.shape)], axis=0), np.concatenate([y, y], axis=0), xq


def _duplicate_copy(X, y, xq, rng, fid, gen):
    return np.concatenate([X, X], axis=0), np.concatenate([y, y], axis=0), xq


def _gauss_gen(X, y, xq, rng, fid, gen):
    xs, ys = gen.sample(X, y, rng)
    return np.concatenate([X, xs], axis=0), np.concatenate([y, ys], axis=0), xq


def _test_cfa(X, y, xq, rng, fid, gen):
    return X, y, augment(xq, fid)


_HANDLERS = {
    "base": _base,
    "cfa": _cfa,
    "abi": _abi,
    "noise_replace": _noise_replace,
    "jitter_copy": _jitter_copy,
    "duplicate_copy": _duplicate_copy,
    "gauss_gen": _gauss_gen,
    "test_cfa": _test_cfa,
}


def apply_augmentation(method, X, y, xq, rng, filter_id="f", generator=None):
    gen = generator or JointGaussianGenerator()
    fn = _HANDLERS[method]
    return fn(X, y, xq, rng, filter_id, gen)
