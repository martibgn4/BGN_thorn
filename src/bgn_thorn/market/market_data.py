"""Aggregate container: discount curve + forward curves + vol surfaces + correlations."""

from dataclasses import dataclass
from datetime import date

from .correlation import CorrelationMatrix
from .curves import DiscountCurve, ForwardCurve
from .vol_surface import VolSurface


@dataclass
class MarketData:
    valuation_date: date
    discount_curve: DiscountCurve
    forward_curves: dict[str, ForwardCurve]
    vol_surfaces: dict[str, VolSurface]
    correlations: CorrelationMatrix
