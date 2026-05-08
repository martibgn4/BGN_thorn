"""Monte Carlo engine for vanilla and two-asset options on futures."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..core.daycount import DayCount, year_fraction
from ..instruments.base import Instrument
from ..instruments.exotics import MaxOfTwoOption, MinOfTwoOption
from ..instruments.vanilla import EuropeanOption, OptionType
from ..market.market_data import MarketData
from .base import Pricer, PricingResult


@dataclass
class MonteCarloPricer(Pricer):
    n_paths: int = 100_000
    seed: int = 42
    antithetic: bool = True
    basis: DayCount = DayCount.ACT_365F

    def price(self, instrument: Instrument, market: MarketData) -> PricingResult:
        if isinstance(instrument, EuropeanOption):
            return self._price_vanilla(instrument, market)
        if isinstance(instrument, (MinOfTwoOption, MaxOfTwoOption)):
            return self._price_two_asset(instrument, market)
        raise TypeError(f"MonteCarloPricer does not support {type(instrument).__name__}")

    def _draw_normals(self, n: int, dim: int) -> np.ndarray:
        rng = np.random.default_rng(self.seed)
        if self.antithetic:
            half = n // 2
            base = rng.standard_normal(size=(half, dim))
            return np.concatenate([base, -base], axis=0)
        return rng.standard_normal(size=(n, dim))

    def _price_vanilla(self, opt: EuropeanOption, market: MarketData) -> PricingResult:
        t = year_fraction(market.valuation_date, opt.expiry, self.basis)
        f = market.forward_curves[opt.underlying].forward(t)
        sigma = market.vol_surfaces[opt.underlying].vol(opt.strike, t)
        df = market.discount_curve.discount_factor(t)
        z = self._draw_normals(self.n_paths, 1)[:, 0]
        sqrt_t = math.sqrt(t)
        f_t = f * np.exp(sigma * sqrt_t * z - 0.5 * sigma * sigma * t)
        payoff = np.maximum(opt.option_type.sign * (f_t - opt.strike), 0.0)
        return _summarize(df * payoff)

    def _price_two_asset(
        self, opt: MinOfTwoOption | MaxOfTwoOption, market: MarketData
    ) -> PricingResult:
        a, b = opt.underlying_a, opt.underlying_b
        t = year_fraction(market.valuation_date, opt.expiry, self.basis)
        f1 = market.forward_curves[a].forward(t)
        f2 = market.forward_curves[b].forward(t)
        s1 = market.vol_surfaces[a].vol(opt.strike, t)
        s2 = market.vol_surfaces[b].vol(opt.strike, t)
        rho = market.correlations.get(a, b)
        df = market.discount_curve.discount_factor(t)
        sqrt_t = math.sqrt(t)

        z = self._draw_normals(self.n_paths, 2)
        z1 = z[:, 0]
        z2 = rho * z1 + math.sqrt(max(1.0 - rho * rho, 0.0)) * z[:, 1]

        f1_t = f1 * np.exp(s1 * sqrt_t * z1 - 0.5 * s1 * s1 * t)
        f2_t = f2 * np.exp(s2 * sqrt_t * z2 - 0.5 * s2 * s2 * t)
        underlying = np.minimum(f1_t, f2_t) if isinstance(opt, MinOfTwoOption) else np.maximum(
            f1_t, f2_t
        )
        payoff = np.maximum(opt.option_type.sign * (underlying - opt.strike), 0.0)
        return _summarize(df * payoff)


def _summarize(discounted_payoffs: np.ndarray) -> PricingResult:
    n = discounted_payoffs.size
    mean = float(discounted_payoffs.mean())
    stderr = float(discounted_payoffs.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    return PricingResult(
        price=mean,
        diagnostics={"std_error": stderr, "n_paths": float(n)},
    )
