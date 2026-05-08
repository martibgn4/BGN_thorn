import math
from datetime import date

from bgn_thorn.instruments.vanilla import EuropeanOption, OptionType
from bgn_thorn.market.correlation import CorrelationMatrix
from bgn_thorn.market.curves import FlatDiscountCurve, FlatForwardCurve
from bgn_thorn.market.market_data import MarketData
from bgn_thorn.market.vol_surface import FlatVolSurface
from bgn_thorn.pricers.analytical import Black76Pricer
from bgn_thorn.pricers.monte_carlo import MonteCarloPricer


def _market(f: float, sigma: float, df_rate: float = 0.0) -> MarketData:
    return MarketData(
        valuation_date=date(2026, 1, 1),
        discount_curve=FlatDiscountCurve(rate=df_rate),
        forward_curves={"test_TTF": FlatForwardCurve(f)},
        vol_surfaces={"test_TTF": FlatVolSurface(sigma)},
        correlations=CorrelationMatrix(),
    )


def test_put_call_parity() -> None:
    market = _market(f=100.0, sigma=0.25, df_rate=0.03)
    expiry = date(2027, 1, 1)
    call = EuropeanOption("test_TTF", 100.0, expiry, OptionType.CALL)
    put = EuropeanOption("test_TTF", 100.0, expiry, OptionType.PUT)
    pricer = Black76Pricer()
    df = market.discount_curve.discount_factor(1.0)
    parity = pricer.price(call, market).price - pricer.price(put, market).price
    assert math.isclose(parity, df * (100.0 - 100.0), abs_tol=1e-10)


def test_atm_call_against_known_value() -> None:
    market = _market(f=100.0, sigma=0.20, df_rate=0.0)
    expiry = date(2027, 1, 1)
    opt = EuropeanOption("test_TTF", 100.0, expiry, OptionType.CALL)
    price = Black76Pricer().price(opt, market).price
    assert math.isclose(price, 7.965567455405795, rel_tol=1e-8)


def test_black76_matches_monte_carlo() -> None:
    market = _market(f=85.0, sigma=0.30, df_rate=0.04)
    opt = EuropeanOption("test_TTF", 80.0, date(2027, 1, 1), OptionType.CALL)
    cf = Black76Pricer().price(opt, market).price
    mc = MonteCarloPricer(n_paths=200_000, seed=1).price(opt, market)
    assert abs(cf - mc.price) < 5.0 * mc.diagnostics["std_error"] + 1e-3
