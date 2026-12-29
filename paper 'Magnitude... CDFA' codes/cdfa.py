"""CDFA weight profiles and redistribution operators."""

from core.constants import W, ALPHA, VOL_WINDOW, VOL_POWER, CCF_BLOCK, JITTER_SIGMA, NOISE_SIGMA
from core.weights import minmax, unit_mean, volatility_profile, cdfa_weights, preset_b_weights, ccf_weights, xi_returns, phi_signed, corr_cdfa_weights, profile_dispatch
from core.redistribution import perturb, jitter, scaled_noise, augment, RedistributionRule, rule_for
