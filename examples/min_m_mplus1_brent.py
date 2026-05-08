"""Price a call on min(Brent M, Brent M+1) using closed-form Stulz and Monte Carlo."""

from __future__ import annotations

from datetime import date

from bgn_thorn.instruments.exotics import MinOfTwoOption
from bgn_thorn.instruments.vanilla import OptionType
from bgn_thorn.market.correlation import CorrelationMatrix
from bgn_thorn.market.curves import FlatDiscountCurve, FlatForwardCurve
from bgn_thorn.market.market_data import MarketData
from bgn_thorn.market.vol_surface import FlatVolSurface
from bgn_thorn.pricers.analytical import StulzMinMaxPricer
from bgn_thorn.pricers.monte_carlo import MonteCarloPricer
from bgn_thorn.products.brent.calendar import BrentCalendar


def main() -> None:
    valuation = date(2026, 5, 8)
    cal = BrentCalendar()
    expiry = cal.option_expiry("2026-08")

    f_m, f_m1 = 78.50, 78.00
    sigma_m, sigma_m1 = 0.32, 0.30
    rho = 0.97
    strike = 78.00

    market = MarketData(
        valuation_date=valuation,
        discount_curve=FlatDiscountCurve(rate=0.04),
        forward_curves={"BRENT_M": FlatForwardCurve(f_m), "BRENT_M+1": FlatForwardCurve(f_m1)},
        vol_surfaces={"BRENT_M": FlatVolSurface(sigma_m), "BRENT_M+1": FlatVolSurface(sigma_m1)},
        correlations=CorrelationMatrix(),
    )
    market.correlations.set("BRENT_M", "BRENT_M+1", rho)

    option = MinOfTwoOption(
        underlying_a="BRENT_M",
        underlying_b="BRENT_M+1",
        strike=strike,
        expiry=expiry,
        option_type=OptionType.CALL,
    )

    closed_form = StulzMinMaxPricer().price(option, market)
    mc = MonteCarloPricer(n_paths=200_000, seed=7).price(option, market)

    print(f"Brent M, M+1 min option (call), expiry {expiry}, K={strike}")
    print(f"  F_M = {f_m}, F_M+1 = {f_m1}, sigma=({sigma_m}, {sigma_m1}), rho={rho}")
    print(f"  Stulz closed-form : {closed_form.price:.4f}")
    print(f"  Monte Carlo       : {mc.price:.4f}  (stderr {mc.diagnostics['std_error']:.4f})")
    print(f"  Difference        : {closed_form.price - mc.price:+.4f}")


if __name__ == "__main__":
    main()
