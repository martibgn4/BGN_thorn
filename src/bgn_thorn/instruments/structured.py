"""Structured products: swaps, asians, calendar spreads."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from .base import Instrument
from .vanilla import OptionType


@dataclass
class CommoditySwap(Instrument):
    underlying: str
    fixed_price: float
    fixing_dates: list[date]

    def underlyings(self) -> list[str]:
        return [self.underlying]


@dataclass
class AsianOption(Instrument):
    underlying: str
    strike: float
    averaging_dates: list[date]
    option_type: OptionType

    def underlyings(self) -> list[str]:
        return [self.underlying]


@dataclass
class CalendarSpreadOption(Instrument):
    near_underlying: str
    far_underlying: str
    strike: float
    expiry: date
    option_type: OptionType

    def underlyings(self) -> list[str]:
        return [self.near_underlying, self.far_underlying]
