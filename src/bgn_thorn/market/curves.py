"""Discount and forward curves."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


class DiscountCurve(ABC):
    @abstractmethod
    def discount_factor(self, t: float) -> float: ...

    def zero_rate(self, t: float) -> float:
        if t <= 0.0:
            return 0.0
        return -math.log(self.discount_factor(t)) / t


@dataclass
class FlatDiscountCurve(DiscountCurve):
    rate: float

    def discount_factor(self, t: float) -> float:
        return math.exp(-self.rate * max(t, 0.0))


@dataclass
class InterpolatedZeroCurve(DiscountCurve):
    times: list[float]
    zero_rates: list[float]

    def __post_init__(self) -> None:
        order = np.argsort(self.times)
        self._t = np.asarray(self.times, dtype=float)[order]
        self._r = np.asarray(self.zero_rates, dtype=float)[order]

    def discount_factor(self, t: float) -> float:
        if t <= 0.0:
            return 1.0
        r = float(np.interp(t, self._t, self._r))
        return math.exp(-r * t)


class ForwardCurve(ABC):
    @abstractmethod
    def forward(self, t: float) -> float: ...


@dataclass
class FlatForwardCurve(ForwardCurve):
    price: float

    def forward(self, t: float) -> float:
        return self.price


@dataclass
class InterpolatedForwardCurve(ForwardCurve):
    times: list[float]
    prices: list[float]

    def __post_init__(self) -> None:
        order = np.argsort(self.times)
        self._t = np.asarray(self.times, dtype=float)[order]
        self._p = np.asarray(self.prices, dtype=float)[order]

    def forward(self, t: float) -> float:
        return float(np.interp(t, self._t, self._p))
