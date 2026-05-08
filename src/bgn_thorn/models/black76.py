"""Black-76 lognormal model for options on futures."""

from dataclasses import dataclass

from .base import Model


@dataclass
class Black76(Model):
    forward: float
    vol: float
    discount_factor: float
    time_to_expiry: float

    def name(self) -> str:
        return "Black76"
