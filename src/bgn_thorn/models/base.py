"""Base model interface."""

from abc import ABC, abstractmethod


class Model(ABC):
    @abstractmethod
    def name(self) -> str: ...
