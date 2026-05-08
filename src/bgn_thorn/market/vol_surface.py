"""Implied volatility surfaces."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


class VolSurface(ABC):
    @abstractmethod
    def vol(self, strike: float, expiry: float) -> float: ...

    def atm_vol(self, expiry: float) -> float:
        return self.vol(strike=0.0, expiry=expiry)


@dataclass
class FlatVolSurface(VolSurface):
    sigma: float

    def vol(self, strike: float, expiry: float) -> float:
        return self.sigma


@dataclass
class TermStructureVolSurface(VolSurface):
    times: list[float]
    vols: list[float]

    def __post_init__(self) -> None:
        order = np.argsort(self.times)
        self._t = np.asarray(self.times, dtype=float)[order]
        self._v = np.asarray(self.vols, dtype=float)[order]

    def vol(self, strike: float, expiry: float) -> float:
        return float(np.interp(expiry, self._t, self._v))
