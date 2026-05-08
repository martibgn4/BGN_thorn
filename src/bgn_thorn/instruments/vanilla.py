"""Vanilla options on a single futures underlying."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from enum import Enum

from .base import Instrument


class OptionType(str, Enum):
    CALL = "Call"
    PUT = "Put"

    @property
    def sign(self) -> int:
        return 1 if self is OptionType.CALL else -1


@dataclass
class EuropeanOption(Instrument):
    underlying: str
    strike: float
    expiry: date
    option_type: OptionType

    def underlyings(self) -> list[str]:
        return [self.underlying]


@dataclass
class AmericanOption(Instrument):
    underlying: str
    strike: float
    expiry: date
    option_type: OptionType

    def underlyings(self) -> list[str]:
        return [self.underlying]
