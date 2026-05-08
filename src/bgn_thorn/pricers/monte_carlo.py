"""Monte Carlo engine for vanilla and multi-asset options on futures."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..core.daycount import DayCount, year_fraction
from ..instruments.base import Instrument
from ..instruments.exotics import MaxOfTwoOption, MinOfThreeOption, MinOfTwoOption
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
        if isinstance(instrument, MinOfThreeOption):
            return self._price_three_asset(instrument, market)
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
        underlying = np.minimum(f1_t, f2_t) if isinstance(opt, MinOfTwoOption) else np.maximum(f1_t, f2_t)
        payoff = np.maximum(opt.option_type.sign * (underlying - opt.strike), 0.0)
        return _summarize(df * payoff)

    def _price_three_asset(
        self, opt: MinOfThreeOption, market: MarketData, with_greeks=True
    ) -> PricingResult:
        names = (opt.underlying_a, opt.underlying_b, opt.underlying_c)
        t = year_fraction(market.valuation_date, opt.expiry, self.basis)
        forwards = np.array([market.forward_curves[u].forward(t) for u in names])
        sigmas = np.array([market.vol_surfaces[u].vol(opt.strike, t) for u in names])
        df = market.discount_curve.discount_factor(t)
        sqrt_t = math.sqrt(t)

        pairs = [(0, 1), (0, 2), (1, 2)]
        rhos = np.array([market.correlations.get(names[i], names[j]) for i, j in pairs])

        z = self._draw_normals(self.n_paths, 3)
        sign = opt.option_type.sign
        strike = opt.strike

        def evaluate(f: np.ndarray, s: np.ndarray, r: np.ndarray) -> tuple[float, float]:
            corr = np.array(
                [
                    [1.0,  r[0], r[1]],
                    [r[0], 1.0,  r[2]],
                    [r[1], r[2], 1.0],
                ]
            )
            chol = np.linalg.cholesky(corr)
            correlated = z @ chol.T
            log_paths = s * sqrt_t * correlated - 0.5 * s * s * t
            f_t = f * np.exp(log_paths)
            underlying = np.min(f_t, axis=1)
            payoff = np.maximum(sign * (underlying - strike), 0.0)
            discounted = df * payoff
            n = discounted.size
            mean = float(discounted.mean())
            stderr = float(discounted.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
            return mean, stderr

        base_price, base_stderr = evaluate(forwards, sigmas, rhos)

        h_f_rel = 0.01
        h_sigma = 1.0e-3
        h_rho = 1.0e-3
        rho_clip = 1.0 - 1.0e-6

        greeks: dict[str, float] = {}

        if with_greeks:
            for i, name in enumerate(names):
                h_f = h_f_rel * forwards[i]
                f_up = forwards.copy(); f_up[i] += h_f
                f_dn = forwards.copy(); f_dn[i] -= h_f
                v_f_up, _ = evaluate(f_up, sigmas, rhos)
                v_f_dn, _ = evaluate(f_dn, sigmas, rhos)
                greeks[f"delta_{name}"] = (v_f_up - v_f_dn) / (2.0 * h_f)
                greeks[f"gamma_{name}"] = (v_f_up - 2.0 * base_price + v_f_dn) / (h_f * h_f)

                s_up = sigmas.copy(); s_up[i] += h_sigma
                s_dn = sigmas.copy(); s_dn[i] = max(sigmas[i] - h_sigma, 1.0e-8)
                denom_sigma = (s_up[i] - sigmas[i]) + (sigmas[i] - s_dn[i])
                v_s_up, _ = evaluate(forwards, s_up, rhos)
                v_s_dn, _ = evaluate(forwards, s_dn, rhos)
                greeks[f"vega_{name}"] = (v_s_up - v_s_dn) / denom_sigma

            for k, (i, j) in enumerate(pairs):
                a, b = names[i], names[j]
                r_up = rhos.copy(); r_up[k] = min(rhos[k] + h_rho, rho_clip)
                r_dn = rhos.copy(); r_dn[k] = max(rhos[k] - h_rho, -rho_clip)
                denom_rho = (r_up[k] - rhos[k]) + (rhos[k] - r_dn[k])
                v_r_up, _ = evaluate(forwards, sigmas, r_up)
                v_r_dn, _ = evaluate(forwards, sigmas, r_dn)
                greeks[f"corr_{a}_{b}"] = (v_r_up - v_r_dn) / denom_rho

        return PricingResult(
            price=base_price,
            greeks=greeks,
            diagnostics={"std_error": base_stderr, "n_paths": float(self.n_paths)},
        )


def _summarize(discounted_payoffs: np.ndarray) -> PricingResult:
    n = discounted_payoffs.size
    mean = float(discounted_payoffs.mean())
    stderr = float(discounted_payoffs.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    return PricingResult(
        price=mean,
        diagnostics={"std_error": stderr, "n_paths": float(n)},
    )
