import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from . import weights as cdfa_w
from .redistribution import augment as cdfa_aug
from . import transforms as aug
from .learners import knn_next

T = 15                  # learner input length

TRAIN_WINDOW = 300      # windows in one library

STRIDE = 3              # how far the forecast origin moves

CLIP_LO, CLIP_HI = 0.67, 1.5

SEED = 42

MIN_PRED = 10

YEARS = range(2012, 2026)

BOOT = 5000

METHODS = ['none', 'cdfa',
           'ww30', 'ww15',            # window warping, two slice fractions
           'mw20', 'mw10', 'mw04',    # magnitude warping, three sigmas
           'fmask', 'fmix']           # FrAug, one rFFT band

WW_FRAC = {'ww30': 0.3, 'ww15': 0.15}

MAG_SIGMA = {'mw20': 0.2, 'mw10': 0.01, 'mw04': 0.004}

FREQ_RATE = 0.1         # one of the nine rFFT bins of a 16-point segment

TABLE_ORDER = ['none', 'cdfa', 'ww15', 'mw04', 'fmask', 'fmix']

EXTRA_ORDER = ['ww30', 'mw10', 'mw20']

LABEL = {
    'none':  'None (no augmentation)',
    'cdfa':  'CDFA (Proposed)',
    'ww15':  'Window warping [5]',
    'mw04':  'Magnitude warping [6]',
    'fmask': 'FrAug masking [7]',
    'fmix':  'FrAug mixing [7]',
    'ww30':  'Window warping, f=0.30',
    'mw10':  'Magnitude warping, sigma=0.01',
    'mw20':  'Magnitude warping, sigma=0.20 (published)',
}

from dataclasses import dataclass

@dataclass(frozen=True)
class MethodSpec:
    key: str
    label: str
    in_main: bool

def method_spec(key):
    return MethodSpec(key, LABEL[key], key in TABLE_ORDER)

def apply_method(method, Xtr, ytr, rng, phi):
    """Rewrite every window of one library; return the new library."""
    if method == 'none':
        return Xtr
    if method == 'cdfa':
        return cdfa_aug(Xtr, 'cdfa', phi, rng)
    if method in WW_FRAC:
        return np.array([aug.window_warp(x, rng, frac=WW_FRAC[method])
                         for x in Xtr])
    if method in MAG_SIGMA:
        return np.array([aug.magnitude_warp(x, rng, sigma=MAG_SIGMA[method])
                         for x in Xtr])
    if method == 'fmask':
        return np.array([aug.freq_mask(x, y, rng, mu=FREQ_RATE)[0]
                         for x, y in zip(Xtr, ytr)])
    if method == 'fmix':
        partner = rng.permutation(len(Xtr))
        return np.array([aug.freq_mix(x, y, Xtr[j], ytr[j], rng,
                                      mu=FREQ_RATE)[0]
                         for (x, y), j in zip(zip(Xtr, ytr), partner)])
    raise ValueError(method)

def evaluate_unit(values, ys, ye, method, rng):
    """MAE of one method on one (ticker, year) cell, plus its dose."""
    prefix = values[:ye + 1]
    lo, hi = float(prefix.min()), float(prefix.max())
    ns = (prefix - lo) / (hi - lo) if hi - lo > 1e-12 else prefix * 0.0
    sw = sliding_window_view(ns, T)
    phi = cdfa_w.cdfa_weights(ns, T, ys - 1) if method == 'cdfa' else None

    preds, actuals, dose = [], [], []
    prev = None
    for idx in range(ys, ye + 1, STRIDE):
        if idx - TRAIN_WINDOW < T:
            continue
        Xtr = np.ascontiguousarray(sw[idx - TRAIN_WINDOW: idx - T])
        if len(Xtr) < 10:
            continue
        ytr = ns[idx - TRAIN_WINDOW + T: idx]
        q = np.ascontiguousarray(sw[idx - T])

        Xa = apply_method(method, Xtr, ytr, rng, phi)
        if not dose:
            sd = float(np.mean(np.std(Xtr, axis=1)))
            dose.append(float(np.mean(np.abs(Xa - Xtr))) / sd
                        if sd > 1e-12 else 0.0)

        p = knn_next(Xa, ytr, q)
        if prev is not None and abs(prev) > 1e-12:
            p = min(max(p, prev * CLIP_LO), prev * CLIP_HI)
        prev = p
        preds.append(p * (hi - lo) + lo)
        actuals.append(float(ns[idx]) * (hi - lo) + lo)

    if len(preds) < MIN_PRED:
        return None
    mae = float(np.mean(np.abs(np.array(preds) - np.array(actuals))))
    return mae, dose[0], len(preds)

def run_ticker(job):
    """All cells of one ticker; the RNG restarts for each method."""
    ticker, values, years = job
    rows = []
    for method in METHODS:
        rng = np.random.RandomState(SEED)
        for yr in YEARS:
            idx = np.where(years == yr)[0]
            if len(idx) < 50:
                continue
            ys, ye = int(idx[0]), int(idx[-1])
            if ys < TRAIN_WINDOW + T:
                continue
            out = evaluate_unit(values, ys, ye, method, rng)
            if out is None:
                continue
            mae, dose, n = out
            rows.append(dict(Ticker=ticker, Year=yr, Method=method,
                             MAE=mae, Dose=dose, N=n))
    return rows
