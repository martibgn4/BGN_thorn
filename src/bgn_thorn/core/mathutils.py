"""Math helpers: normal CDF/PDF, bivariate normal CDF."""

from __future__ import annotations

import numpy as np
from scipy.stats import multivariate_normal, norm


def norm_cdf(x: float) -> float:
    return float(norm.cdf(x))


def norm_pdf(x: float) -> float:
    return float(norm.pdf(x))


def bivariate_norm_cdf(a: float, b: float, rho: float) -> float:
    if rho >= 1.0 - 1e-12:
        return float(norm.cdf(min(a, b)))
    if rho <= -1.0 + 1e-12:
        lower = max(0.0, norm.cdf(a) + norm.cdf(b) - 1.0)
        return float(lower)
    cov = np.array([[1.0, rho], [rho, 1.0]])
    return float(multivariate_normal(mean=[0.0, 0.0], cov=cov).cdf([a, b]))
