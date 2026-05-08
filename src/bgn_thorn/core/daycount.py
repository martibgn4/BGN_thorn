"""Day-count conventions."""

from datetime import date
from enum import Enum


class DayCount(str, Enum):
    ACT_365F = "ACT/365F"
    ACT_360 = "ACT/360"
    THIRTY_360 = "30/360"


def year_fraction(start: date, end: date, basis: DayCount = DayCount.ACT_365F) -> float:
    if basis is DayCount.ACT_365F:
        return (end - start).days / 365.0
    if basis is DayCount.ACT_360:
        return (end - start).days / 360.0
    if basis is DayCount.THIRTY_360:
        d1, d2 = min(start.day, 30), min(end.day, 30) if start.day == 31 else end.day
        days = 360 * (end.year - start.year) + 30 * (end.month - start.month) + (d2 - d1)
        return days / 360.0
    raise ValueError(f"unknown basis {basis}")
