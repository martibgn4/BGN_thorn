import math

from bgn_thorn.core.mathutils import bivariate_norm_cdf, norm_cdf, norm_pdf


def test_norm_cdf_known_values() -> None:
    assert math.isclose(norm_cdf(0.0), 0.5, abs_tol=1e-12)
    assert math.isclose(norm_cdf(1.96), 0.9750021048, abs_tol=1e-6)


def test_norm_pdf_zero() -> None:
    assert math.isclose(norm_pdf(0.0), 1.0 / math.sqrt(2.0 * math.pi), abs_tol=1e-12)


def test_bivariate_independence() -> None:
    val = bivariate_norm_cdf(0.5, 0.3, 0.0)
    assert math.isclose(val, norm_cdf(0.5) * norm_cdf(0.3), rel_tol=1e-6)


def test_bivariate_perfect_correlation() -> None:
    val = bivariate_norm_cdf(0.5, 1.2, 1.0)
    assert math.isclose(val, norm_cdf(0.5), rel_tol=1e-6)
