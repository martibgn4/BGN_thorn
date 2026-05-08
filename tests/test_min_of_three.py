import math
from datetime import date

from bgn_thorn.instruments.exotics import MinOfThreeOption, MinOfTwoOption
from bgn_thorn.instruments.vanilla import OptionType
from bgn_thorn.market.correlation import CorrelationMatrix
from bgn_thorn.market.curves import FlatDiscountCurve, FlatForwardCurve
from bgn_thorn.market.market_data import MarketData
from bgn_thorn.market.vol_surface import FlatVolSurface
from bgn_thorn.pricers.monte_carlo import MonteCarloPricer


def _market3(
    f: dict[str, float], s: dict[str, float], rho: dict[tuple[str, str], float]
) -> MarketData:
    market = MarketData(
        valuation_date=date(2026, 1, 1),
        discount_curve=FlatDiscountCurve(rate=0.04),
        forward_curves={u: FlatForwardCurve(p) for u, p in f.items()},
        vol_surfaces={u: FlatVolSurface(v) for u, v in s.items()},
        correlations=CorrelationMatrix(),
    )
    for (a, b), r in rho.items():
        market.correlations.set(a, b, r)
    return market


def test_min3_call_smoke() -> None:
    market = _market3(
        f={"A": 80.0, "B": 82.0, "C": 81.0},
        s={"A": 0.30, "B": 0.28, "C": 0.32},
        rho={("A", "B"): 0.90, ("A", "C"): 0.85, ("B", "C"): 0.92},
    )
    opt = MinOfThreeOption("A", "B", "C", 80.0, date(2027, 1, 1), OptionType.CALL)
    result = MonteCarloPricer(n_paths=100_000, seed=3).price(opt, market)
    assert result.price > 0.0
    assert 0.0 < result.diagnostics["std_error"] < result.price


def test_min3_reduces_to_min2_when_third_dominates() -> None:
    """A third asset with huge forward and ~zero vol can never be the minimum,
    so the three-asset min option must equal the two-asset min option."""
    market = _market3(
        f={"A": 80.0, "B": 82.0, "C": 1.0e6},
        s={"A": 0.30, "B": 0.28, "C": 1.0e-6},
        rho={("A", "B"): 0.95, ("A", "C"): 0.0, ("B", "C"): 0.0},
    )
    expiry = date(2027, 1, 1)
    opt3 = MinOfThreeOption("A", "B", "C", 80.0, expiry, OptionType.CALL)
    opt2 = MinOfTwoOption("A", "B", 80.0, expiry, OptionType.CALL)
    pricer = MonteCarloPricer(n_paths=200_000, seed=1)
    p3 = pricer.price(opt3, market).price
    p2 = pricer.price(opt2, market).price
    assert math.isclose(p3, p2, rel_tol=2e-2, abs_tol=5e-3)


def test_min3_is_bounded_above_by_each_pair() -> None:
    """min(F1,F2,F3) <= min of any pair, so the call must be cheaper."""
    market = _market3(
        f={"A": 80.0, "B": 82.0, "C": 78.0},
        s={"A": 0.30, "B": 0.28, "C": 0.32},
        rho={("A", "B"): 0.90, ("A", "C"): 0.85, ("B", "C"): 0.92},
    )
    expiry = date(2027, 1, 1)
    pricer = MonteCarloPricer(n_paths=200_000, seed=5)
    opt3 = MinOfThreeOption("A", "B", "C", 78.0, expiry, OptionType.CALL)
    res3 = pricer.price(opt3, market)
    tol = 5.0 * res3.diagnostics["std_error"]
    for a, b in [("A", "B"), ("A", "C"), ("B", "C")]:
        opt2 = MinOfTwoOption(a, b, 78.0, expiry, OptionType.CALL)
        p2 = pricer.price(opt2, market).price
        assert res3.price <= p2 + tol


def test_min3_put_call_parity() -> None:
    """call - put = df * (E[min] - K). Use two MC runs with the same paths."""
    market = _market3(
        f={"A": 90.0, "B": 88.0, "C": 92.0},
        s={"A": 0.25, "B": 0.27, "C": 0.23},
        rho={("A", "B"): 0.85, ("A", "C"): 0.80, ("B", "C"): 0.90},
    )
    expiry = date(2027, 1, 1)
    pricer = MonteCarloPricer(n_paths=200_000, seed=42)
    call = MinOfThreeOption("A", "B", "C", 88.0, expiry, OptionType.CALL)
    put = MinOfThreeOption("A", "B", "C", 88.0, expiry, OptionType.PUT)
    forward_call = MinOfThreeOption("A", "B", "C", 0.0, expiry, OptionType.CALL)
    df = market.discount_curve.discount_factor(1.0)
    expected_min_minus_zero = pricer.price(forward_call, market).price / df
    parity_lhs = pricer.price(call, market).price - pricer.price(put, market).price
    parity_rhs = df * (expected_min_minus_zero - 88.0)
    assert math.isclose(parity_lhs, parity_rhs, abs_tol=5e-2)


def test_min3_greeks_present_and_finite() -> None:
    market = _market3(
        f={"A": 80.0, "B": 82.0, "C": 81.0},
        s={"A": 0.30, "B": 0.28, "C": 0.32},
        rho={("A", "B"): 0.90, ("A", "C"): 0.85, ("B", "C"): 0.92},
    )
    opt = MinOfThreeOption("A", "B", "C", 80.0, date(2027, 1, 1), OptionType.CALL)
    result = MonteCarloPricer(n_paths=50_000, seed=3).price(opt, market)
    expected = {
        "delta_A", "delta_B", "delta_C",
        "gamma_A", "gamma_B", "gamma_C",
        "vega_A", "vega_B", "vega_C",
        "corr_A_B", "corr_A_C", "corr_B_C",
    }
    assert set(result.greeks) == expected
    for key, value in result.greeks.items():
        assert math.isfinite(value), f"{key}={value} not finite"


def test_min3_call_deltas_nonneg_put_deltas_nonpos() -> None:
    market = _market3(
        f={"A": 80.0, "B": 82.0, "C": 81.0},
        s={"A": 0.30, "B": 0.28, "C": 0.32},
        rho={("A", "B"): 0.90, ("A", "C"): 0.85, ("B", "C"): 0.92},
    )
    expiry = date(2027, 1, 1)
    pricer = MonteCarloPricer(n_paths=100_000, seed=21)
    call = MinOfThreeOption("A", "B", "C", 80.0, expiry, OptionType.CALL)
    put = MinOfThreeOption("A", "B", "C", 80.0, expiry, OptionType.PUT)
    res_call = pricer.price(call, market)
    res_put = pricer.price(put, market)
    noise = 5.0 * res_call.diagnostics["std_error"]
    for name in ["A", "B", "C"]:
        assert res_call.greeks[f"delta_{name}"] >= -noise
        assert res_put.greeks[f"delta_{name}"] <= noise


def test_min3_deep_itm_delta_sum_identity() -> None:
    """Deep ITM call with uniform forwards F: sum of deltas = (V + df*K)/F.

    Derivation: V = df*(E[min]-K); pathwise dV/dF_i = df*E[Y_i*1{F_i*Y_i is min}]
    where Y_i = F_i(T)/F_i. For F_1=F_2=F_3=F, summing yields (df/F)*E[min].
    """
    F, K = 100.0, 1.0
    market = _market3(
        f={"A": F, "B": F, "C": F},
        s={"A": 0.20, "B": 0.20, "C": 0.20},
        rho={("A", "B"): 0.5, ("A", "C"): 0.5, ("B", "C"): 0.5},
    )
    opt = MinOfThreeOption("A", "B", "C", K, date(2027, 1, 1), OptionType.CALL)
    result = MonteCarloPricer(n_paths=200_000, seed=7).price(opt, market)
    df = market.discount_curve.discount_factor(1.0)
    delta_sum = sum(result.greeks[f"delta_{u}"] for u in ["A", "B", "C"])
    expected = (result.price + df * K) / F
    assert math.isclose(delta_sum, expected, rel_tol=2e-2)


def test_min3_symmetric_inputs_yield_symmetric_greeks() -> None:
    """Identical forwards, vols, and pairwise correlations ⇒ per-asset Greeks match."""
    market = _market3(
        f={"A": 100.0, "B": 100.0, "C": 100.0},
        s={"A": 0.25, "B": 0.25, "C": 0.25},
        rho={("A", "B"): 0.7, ("A", "C"): 0.7, ("B", "C"): 0.7},
    )
    opt = MinOfThreeOption("A", "B", "C", 100.0, date(2027, 1, 1), OptionType.CALL)
    result = MonteCarloPricer(n_paths=200_000, seed=33).price(opt, market)
    deltas = [result.greeks[f"delta_{u}"] for u in ["A", "B", "C"]]
    vegas = [result.greeks[f"vega_{u}"] for u in ["A", "B", "C"]]
    corrs = [result.greeks[k] for k in ["corr_A_B", "corr_A_C", "corr_B_C"]]
    assert max(deltas) - min(deltas) < 0.05 * abs(sum(deltas) / 3 + 1e-9) + 0.01
    assert max(vegas) - min(vegas) < 0.10 * abs(sum(vegas) / 3 + 1e-9) + 0.5
    assert max(corrs) - min(corrs) < 0.10 * abs(sum(corrs) / 3 + 1e-9) + 0.5
