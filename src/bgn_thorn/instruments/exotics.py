"""Exotic products: min/max-of-two, barriers."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from .base import Instrument
from .vanilla import OptionType


@dataclass
class MinOfTwoOption(Instrument):
    """Option on min(F_a, F_b) — e.g. min(Brent M, Brent M+1)."""

    underlying_a: str
    underlying_b: str
    strike: float
    expiry: date
    option_type: OptionType

    def underlyings(self) -> list[str]:
        return [self.underlying_a, self.underlying_b]


@dataclass
class MaxOfTwoOption(Instrument):
    underlying_a: str
    underlying_b: str
    strike: float
    expiry: date
    option_type: OptionType

    def underlyings(self) -> list[str]:
        return [self.underlying_a, self.underlying_b]


@dataclass
class MinOfThreeOption(Instrument):
    """Option on min(F_a, F_b, F_c) — three correlated futures."""

    underlying_a: str
    underlying_b: str
    underlying_c: str
    strike: float
    expiry: date
    option_type: OptionType

    def underlyings(self) -> list[str]:
        return [self.underlying_a, self.underlying_b, self.underlying_c]


@dataclass
class BarrierOption(Instrument):
    underlying: str
    strike: float
    barrier: float
    expiry: date
    option_type: OptionType
    barrier_type: str

    def underlyings(self) -> list[str]:
        return [self.underlying]
