"""Closed-form pricers: Black-76 and Stulz min/max-of-two."""

from __future__ import annotations

import math

from ..core.daycount import DayCount, year_fraction
from ..core.mathutils import bivariate_norm_cdf, norm_cdf, norm_pdf
from ..instruments.base import Instrument
from ..instruments.exotics import MaxOfTwoOption, MinOfTwoOption
from ..instruments.vanilla import EuropeanOption, OptionType
from ..market.market_data import MarketData
from .base import Pricer, PricingResult


class Black76Pricer(Pricer):
    def __init__(self, basis: DayCount = DayCount.ACT_365F) -> None:
        self.basis = basis

    def price(self, instrument: Instrument, market: MarketData) -> PricingResult:
        if not isinstance(instrument, EuropeanOption):
            raise TypeError(f"Black76Pricer expects EuropeanOption, got {type(instrument).__name__}")
        f = market.forward_curves[instrument.underlying]
        v = market.vol_surfaces[instrument.underlying]
        t = year_fraction(market.valuation_date, instrument.expiry, self.basis)
        forward = f.forward(t)
        sigma = v.vol(instrument.strike, t)
        df = market.discount_curve.discount_factor(t)
        return _black76(forward, instrument.strike, sigma, t, df, instrument.option_type)


class StulzMinMaxPricer(Pricer):
    """Closed-form for option on min/max of two correlated lognormal forwards."""

    def __init__(self, basis: DayCount = DayCount.ACT_365F) -> None:
        self.basis = basis

    def price(self, instrument: Instrument, market: MarketData) -> PricingResult:
        if not isinstance(instrument, (MinOfTwoOption, MaxOfTwoOption)):
            raise TypeError(
                f"StulzMinMaxPricer expects Min/MaxOfTwoOption, got {type(instrument).__name__}"
            )
        a, b = instrument.underlying_a, instrument.underlying_b
        t = year_fraction(market.valuation_date, instrument.expiry, self.basis)
        f1 = market.forward_curves[a].forward(t)
        f2 = market.forward_curves[b].forward(t)
        s1 = market.vol_surfaces[a].vol(instrument.strike, t)
        s2 = market.vol_surfaces[b].vol(instrument.strike, t)
        rho = market.correlations.get(a, b)
        df = market.discount_curve.discount_factor(t)
        is_min = isinstance(instrument, MinOfTwoOption)
        return _stulz_min_max(
            f1, f2, s1, s2, rho, instrument.strike, t, df, instrument.option_type, is_min
        )


def _black76(
    f: float, k: float, sigma: float, t: float, df: float, option_type: OptionType
) -> PricingResult:
    if t <= 0.0 or sigma <= 0.0:
        intrinsic = max(option_type.sign * (f - k), 0.0)
        return PricingResult(price=df * intrinsic)
    sqrt_t = math.sqrt(t)
    d1 = (math.log(f / k) + 0.5 * sigma * sigma * t) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    sign = option_type.sign
    price = df * sign * (f * norm_cdf(sign * d1) - k * norm_cdf(sign * d2))
    delta = df * sign * norm_cdf(sign * d1)
    gamma = df * norm_pdf(d1) / (f * sigma * sqrt_t)
    vega = df * f * norm_pdf(d1) * sqrt_t
    return PricingResult(
        price=price,
        greeks={"delta": delta, "gamma": gamma, "vega": vega},
        diagnostics={"d1": d1, "d2": d2, "forward": f, "sigma": sigma, "T": t, "df": df},
    )


def _stulz_min_max(
    f1: float,
    f2: float,
    s1: float,
    s2: float,
    rho: float,
    k: float,
    t: float,
    df: float,
    option_type: OptionType,
    is_min: bool,
) -> PricingResult:
    if t <= 0.0:
        underlying = min(f1, f2) if is_min else max(f1, f2)
        intrinsic = max(option_type.sign * (underlying - k), 0.0)
        return PricingResult(price=df * intrinsic)

    sqrt_t = math.sqrt(t)
    sigma_h_sq = s1 * s1 + s2 * s2 - 2.0 * rho * s1 * s2
    sigma_h = math.sqrt(max(sigma_h_sq, 0.0))

    if sigma_h < 1e-12:
        proxy_f = min(f1, f2) if is_min else max(f1, f2)
        proxy_sigma = 0.5 * (s1 + s2)
        return _black76(proxy_f, k, proxy_sigma, t, df, option_type)

    y1 = (math.log(f1 / k) + 0.5 * s1 * s1 * t) / (s1 * sqrt_t)
    y2 = (math.log(f2 / k) + 0.5 * s2 * s2 * t) / (s2 * sqrt_t)
    d = (math.log(f1 / f2) + 0.5 * sigma_h_sq * t) / (sigma_h * sqrt_t)
    rho1 = (s1 - rho * s2) / sigma_h
    rho2 = (s2 - rho * s1) / sigma_h

    call_min = (
        df * f1 * bivariate_norm_cdf(y1, -d, -rho1)
        + df * f2 * bivariate_norm_cdf(y2, d - sigma_h * sqrt_t, -rho2)
        - df * k * bivariate_norm_cdf(y1 - s1 * sqrt_t, y2 - s2 * sqrt_t, rho)
    )

    expected_min = f1 * norm_cdf(-d) + f2 * norm_cdf(d - sigma_h * sqrt_t)
    put_min = call_min - df * (expected_min - k)

    call_1 = _black76(f1, k, s1, t, df, OptionType.CALL).price
    call_2 = _black76(f2, k, s2, t, df, OptionType.CALL).price
    put_1 = _black76(f1, k, s1, t, df, OptionType.PUT).price
    put_2 = _black76(f2, k, s2, t, df, OptionType.PUT).price

    call_max = call_1 + call_2 - call_min
    put_max = put_1 + put_2 - put_min

    if is_min:
        price = call_min if option_type is OptionType.CALL else put_min
    else:
        price = call_max if option_type is OptionType.CALL else put_max

    return PricingResult(
        price=price,
        diagnostics={
            "F1": f1, "F2": f2, "sigma1": s1, "sigma2": s2, "rho": rho,
            "sigma_h": sigma_h, "y1": y1, "y2": y2, "d": d, "T": t, "df": df,
            "call_min": call_min, "put_min": put_min,
            "call_max": call_max, "put_max": put_max,
        },
    )
