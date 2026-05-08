"""Price a call on min(Brent M-1, Brent M, Brent M+1) by Monte Carlo, with Greeks."""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

from bgn_thorn.instruments.exotics import MinOfThreeOption
from bgn_thorn.instruments.vanilla import OptionType
from bgn_thorn.market.correlation import CorrelationMatrix
from bgn_thorn.market.curves import FlatDiscountCurve, FlatForwardCurve
from bgn_thorn.market.market_data import MarketData
from bgn_thorn.market.vol_surface import FlatVolSurface
from bgn_thorn.pricers.base import PricingResult
from bgn_thorn.pricers.monte_carlo import MonteCarloPricer
from bgn_thorn.products.brent.calendar import BrentCalendar


def main() -> None:
    params = {
        "f_mm1": 100.00, "f_m": 96.00, "f_mp1": 93.00,
        "sigma_mm1": 0.34, "sigma_m": 0.32, "sigma_mp1": 0.30,
        "rho": 0.95,
    }
    strike = 0.00
    expiry = BrentCalendar().option_expiry("2026-08")

    result = _price_at(params, strike=strike, n_paths=2_000_000, seed=8)

    print(f"Brent min(M-1, M, M+1) call, expiry {expiry}, K={strike}")
    print(f"  F_M-1 = {params['f_mm1']}, F_M = {params['f_m']}, F_M+1 = {params['f_mp1']}")
    print(
        f"  sigmas = ({params['sigma_mm1']}, {params['sigma_m']}, {params['sigma_mp1']}),"
        f" rho = {params['rho']}"
    )
    print(f"  Price = {result.price:.4f}  (stderr {result.diagnostics['std_error']:.4f})")
    print()
    print("  Greeks:")
    for leg in LEGS:
        print(
            f"    {leg:<11s}  delta={result.greeks[f'delta_{leg}']:+.4f}"
            f"  gamma={result.greeks[f'gamma_{leg}']:+.4f}"
            f"  vega={result.greeks[f'vega_{leg}']:+.4f}"
        )
    print()
    print("  Correlation sensitivities:")
    for a, b in PAIRS:
        print(f"    d/d_rho({a}, {b}) = {result.greeks[f'corr_{a}_{b}']:+.4f}")


LEGS = ("BRENT_M-1", "BRENT_M", "BRENT_M+1")
PAIRS = (("BRENT_M-1", "BRENT_M"), ("BRENT_M-1", "BRENT_M+1"), ("BRENT_M", "BRENT_M+1"))


def _price_at(params: dict[str, float], strike: float, n_paths: int, seed: int) -> PricingResult:
    valuation = date(2026, 5, 8)
    expiry = BrentCalendar().option_expiry("2026-08")
    market = MarketData(
        valuation_date=valuation,
        discount_curve=FlatDiscountCurve(rate=0.00),
        forward_curves={
            "BRENT_M-1": FlatForwardCurve(params["f_mm1"]),
            "BRENT_M": FlatForwardCurve(params["f_m"]),
            "BRENT_M+1": FlatForwardCurve(params["f_mp1"]),
        },
        vol_surfaces={
            "BRENT_M-1": FlatVolSurface(params["sigma_mm1"]),
            "BRENT_M": FlatVolSurface(params["sigma_m"]),
            "BRENT_M+1": FlatVolSurface(params["sigma_mp1"]),
        },
        correlations=CorrelationMatrix(),
    )
    for a, b in PAIRS:
        market.correlations.set(a, b, params["rho"])
    option = MinOfThreeOption(
        underlying_a="BRENT_M-1",
        underlying_b="BRENT_M",
        underlying_c="BRENT_M+1",
        strike=strike,
        expiry=expiry,
        option_type=OptionType.CALL,
    )
    return MonteCarloPricer(n_paths=n_paths, seed=seed).price(option, market)


def plot_greeks_sensitivity(
    out_dir: Path | None = None,
    n_paths: int = 50_000,
    seed: int = 11,
    n_points: int = 11,
) -> None:
    """For each input parameter, sweep its value and plot how the 12 Greeks evolve.

    One figure per parameter (7 figures total), each with a 2x2 grid:
    delta / gamma / vega / correlation sensitivity. PNGs saved under `out_dir`.
    """
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    base = {
        "f_mm1": 100, "f_m": 96, "f_mp1": 93,
        "sigma_mm1": 0.34, "sigma_m": 0.32, "sigma_mp1": 0.30,
        "rho": 0.95,
    }
    strike = 0.0

    sweeps: dict[str, np.ndarray] = {
        "f_mm1": np.linspace(80.0, 110.0, n_points),
        "f_m": np.linspace(80.0, 110.0, n_points),
        "f_mp1": np.linspace(80.0, 110.0, n_points),
        "sigma_mm1": np.linspace(0.10, 0.60, n_points),
        "sigma_m": np.linspace(0.10, 0.60, n_points),
        "sigma_mp1": np.linspace(0.10, 0.60, n_points),
        "rho": np.linspace(0.90, 0.99, n_points),
    }

    out_dir = out_dir or Path(__file__).resolve().parent / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)

    for param, values in sweeps.items():
        all_greeks: list[dict[str, float]] = []
        for v in values:
            params = {**base, param: float(v)}
            all_greeks.append(_price_at(params, strike=strike, n_paths=n_paths, seed=seed).greeks)

        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        for leg in LEGS:
            axes[0, 0].plot(values, [g[f"delta_{leg}"] for g in all_greeks], marker="o", label=leg)
            axes[0, 1].plot(values, [g[f"gamma_{leg}"] for g in all_greeks], marker="o", label=leg)
            axes[1, 0].plot(values, [g[f"vega_{leg}"] for g in all_greeks], marker="o", label=leg)
        for a, b in PAIRS:
            axes[1, 1].plot(values, [g[f"corr_{a}_{b}"] for g in all_greeks], marker="o", label=f"{a}/{b}")

        for ax, title in zip(
            axes.ravel(),
            ("Delta", "Gamma", "Vega", "Correlation sensitivity"),
        ):
            ax.set_title(title)
            ax.set_xlabel(param)
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8)

        fig.suptitle(f"Min(Brent M-1, M, M+1) call: greeks vs {param}")
        fig.tight_layout()
        out = out_dir / f"sensitivity_{param}_paths_{n_paths}.png"
        fig.savefig(out, dpi=120)
        plt.close(fig)
        print(f"  saved {out}")


if __name__ == "__main__":
    # plot_greeks_sensitivity(
    #     n_paths=2_000_000,
    #     n_points=21,
    # )

    # if "--plot" in sys.argv:
    #     plot_greeks_sensitivity()
    # else:
        main()
