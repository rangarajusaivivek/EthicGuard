"""Stage 2: feature-level Gaussian mechanism (input perturbation).

Every released fused vector x in [-1, 1]^d is replaced by x + N(0, sigma^2 I). Training,
thresholding and SHAP then only ever see privatised vectors, so they are post-processing.

Adjacency (replacement):
  record-level: two datasets differ in ONE user-day record -> L2 sensitivity 2*sqrt(d)
  user-level:   they differ in ALL records of one user (at most T days) -> 2*sqrt(d*T)
sigma uses the analytic Gaussian mechanism (Balle & Wang, ICML 2018), valid for any
epsilon > 0. The classic bound sqrt(2 ln(1.25/delta)) * Delta / epsilon is reported for
reference; it is only proven for epsilon < 1.
"""
import math

import numpy as np
from scipy.stats import norm


def classic_sigma(eps, delta, sens):
    return math.sqrt(2 * math.log(1.25 / delta)) * sens / eps


def _delta_of(sigma, eps, sens):
    a = sens / (2 * sigma)
    b = eps * sigma / sens
    return norm.cdf(a - b) - math.exp(eps) * norm.cdf(-a - b)


def analytic_sigma(eps, delta, sens, tol=1e-12):
    lo, hi = 1e-6 * sens, 1e4 * sens
    for _ in range(200):
        mid = (lo + hi) / 2
        if _delta_of(mid, eps, sens) > delta:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol * sens:
            break
    return hi


def record_sensitivity(d):
    return 2.0 * math.sqrt(d)


def user_sensitivity(d, t_days):
    return 2.0 * math.sqrt(d * t_days)


def params(eps, delta, d, unit, t_days=None):
    sens = record_sensitivity(d) if unit == "record" else user_sensitivity(d, t_days)
    return {"unit": unit, "epsilon": eps, "delta": delta, "dim": d, "t_days": t_days,
            "l2_sensitivity": sens, "sigma_analytic": analytic_sigma(eps, delta, sens),
            "sigma_classic": classic_sigma(eps, delta, sens)}


def privatize(X, sigma, rng):
    return (X + rng.normal(0.0, sigma, size=X.shape)).astype(np.float32)
