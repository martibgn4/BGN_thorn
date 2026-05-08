"""Business-day calendars and roll conventions."""

from datetime import date, timedelta
from enum import Enum


class RollConvention(str, Enum):
    FOLLOWING = "Following"
    MODIFIED_FOLLOWING = "ModifiedFollowing"
    PRECEDING = "Preceding"


class BusinessCalendar:
    def __init__(self, holidays: set[date] | None = None) -> None:
        self.holidays: set[date] = holidays or set()

    def is_business_day(self, d: date) -> bool:
        return d.weekday() < 5 and d not in self.holidays

    def adjust(self, d: date, convention: RollConvention = RollConvention.FOLLOWING) -> date:
        if self.is_business_day(d):
            return d
        if convention is RollConvention.FOLLOWING:
            return self._roll(d, +1)
        if convention is RollConvention.PRECEDING:
            return self._roll(d, -1)
        if convention is RollConvention.MODIFIED_FOLLOWING:
            forward = self._roll(d, +1)
            if forward.month != d.month:
                return self._roll(d, -1)
            return forward
        raise ValueError(f"unknown convention {convention}")

    def add_business_days(self, d: date, n: int) -> date:
        step = 1 if n >= 0 else -1
        out = d
        for _ in range(abs(n)):
            out = self._roll(out + timedelta(days=step), step)
        return out

    def _roll(self, d: date, step: int) -> date:
        out = d
        while not self.is_business_day(out):
            out += timedelta(days=step)
        return out
