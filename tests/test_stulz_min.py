import math
from datetime import date

from bgn_thorn.instruments.exotics import MaxOfTwoOption, MinOfTwoOption
from bgn_thorn.instruments.vanilla import EuropeanOption, OptionType
from bgn_thorn.market.correlation import CorrelationMatrix
from bgn_thorn.market.curves import FlatDiscountCurve, FlatForwardCurve
from bgn_thorn.market.market_data import MarketData
from bgn_thorn.market.vol_surface import FlatVolSurface
from bgn_thorn.pricers.analytical import Black76Pricer, StulzMinMaxPricer
from bgn_thorn.pricers.monte_carlo import MonteCarloPricer


def _market(f1: float, f2: float, s1: float, s2: float, rho: float) -> MarketData:
    market = MarketData(
        valuation_date=date(2026, 1, 1),
        discount_curve=FlatDiscountCurve(rate=0.04),
        forward_curves={"A": FlatForwardCurve(f1), "B": FlatForwardCurve(f2)},
        vol_surfaces={"A": FlatVolSurface(s1), "B": FlatVolSurface(s2)},
        correlations=CorrelationMatrix(),
    )
    market.correlations.set("A", "B", rho)
    return market


def _both(option_type: OptionType, expiry: date) -> tuple[MinOfTwoOption, MaxOfTwoOption]:
    mn = MinOfTwoOption("A", "B", strike=80.0, expiry=expiry, option_type=option_type)
    mx = MaxOfTwoOption("A", "B", strike=80.0, expiry=expiry, option_type=option_type)
    return mn, mx


def test_min_call_against_monte_carlo() -> None:
    market = _market(f1=82.0, f2=80.0, s1=0.30, s2=0.28, rho=0.95)
    expiry = date(2027, 1, 1)
    opt, _ = _both(OptionType.CALL, expiry)
    cf = StulzMinMaxPricer().price(opt, market).price
    mc = MonteCarloPricer(n_paths=400_000, seed=11).price(opt, market)
    assert abs(cf - mc.price) < 4.0 * mc.diagnostics["std_error"] + 1e-3


def test_min_put_against_monte_carlo() -> None:
    market = _market(f1=82.0, f2=80.0, s1=0.30, s2=0.28, rho=0.95)
    expiry = date(2027, 1, 1)
    opt, _ = _both(OptionType.PUT, expiry)
    cf = StulzMinMaxPricer().price(opt, market).price
    mc = MonteCarloPricer(n_paths=400_000, seed=12).price(opt, market)
    assert abs(cf - mc.price) < 4.0 * mc.diagnostics["std_error"] + 1e-3


def test_max_plus_min_equals_sum_of_vanillas() -> None:
    market = _market(f1=82.0, f2=80.0, s1=0.30, s2=0.28, rho=0.7)
    expiry = date(2027, 1, 1)
    mn, mx = _both(OptionType.CALL, expiry)
    cf = StulzMinMaxPricer()
    bs = Black76Pricer()
    c1 = bs.price(EuropeanOption("A", 80.0, expiry, OptionType.CALL), market).price
    c2 = bs.price(EuropeanOption("B", 80.0, expiry, OptionType.CALL), market).price
    assert math.isclose(
        cf.price(mn, market).price + cf.price(mx, market).price, c1 + c2, rel_tol=1e-8
    )


def test_min_collapses_to_vanilla_when_one_dominates() -> None:
    """When F1 >> F2, min(F1, F2) ≈ F2, so the min option ≈ vanilla on F2."""
    market = _market(f1=200.0, f2=80.0, s1=0.30, s2=0.28, rho=0.95)
    expiry = date(2027, 1, 1)
    opt, _ = _both(OptionType.CALL, expiry)
    cf = StulzMinMaxPricer().price(opt, market).price
    vanilla = Black76Pricer().price(
        EuropeanOption("B", 80.0, expiry, OptionType.CALL), market
    ).price
    assert math.isclose(cf, vanilla, rel_tol=1e-4)
