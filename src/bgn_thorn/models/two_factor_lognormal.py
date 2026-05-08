"""Two correlated lognormal forwards (e.g. F_M and F_M+1)."""

from dataclasses import dataclass

from .base import Model


@dataclass
class TwoFactorLognormal(Model):
    forward_a: float
    forward_b: float
    vol_a: float
    vol_b: float
    correlation: float
    discount_factor: float
    time_to_expiry: float

    def name(self) -> str:
        return "TwoFactorLognormal"
