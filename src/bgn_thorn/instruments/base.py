"""Base instrument interface."""

from abc import ABC, abstractmethod


class Instrument(ABC):
    @abstractmethod
    def underlyings(self) -> list[str]: ...
