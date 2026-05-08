"""Pricer interface and result container."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from ..instruments.base import Instrument
from ..market.market_data import MarketData


@dataclass
class PricingResult:
    price: float
    greeks: dict[str, float] = field(default_factory=dict)
    diagnostics: dict[str, float] = field(default_factory=dict)


class Pricer(ABC):
    @abstractmethod
    def price(self, instrument: Instrument, market: MarketData) -> PricingResult: ...
