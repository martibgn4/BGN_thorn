"""Correlation matrix between underlyings."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class CorrelationMatrix:
    pairs: dict[tuple[str, str], float] = field(default_factory=dict)

    def set(self, asset_a: str, asset_b: str, rho: float) -> None:
        if not -1.0 <= rho <= 1.0:
            raise ValueError(f"correlation {rho} outside [-1, 1]")
        self.pairs[self._key(asset_a, asset_b)] = rho

    def get(self, asset_a: str, asset_b: str) -> float:
        if asset_a == asset_b:
            return 1.0
        try:
            return self.pairs[self._key(asset_a, asset_b)]
        except KeyError as exc:
            raise KeyError(f"no correlation set for ({asset_a}, {asset_b})") from exc

    @staticmethod
    def _key(a: str, b: str) -> tuple[str, str]:
        return (a, b) if a <= b else (b, a)
