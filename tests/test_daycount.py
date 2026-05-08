import math
from datetime import date

from bgn_thorn.core.daycount import DayCount, year_fraction


def test_act_365f() -> None:
    assert math.isclose(
        year_fraction(date(2026, 1, 1), date(2027, 1, 1), DayCount.ACT_365F),
        365.0 / 365.0,
    )


def test_act_360() -> None:
    assert math.isclose(
        year_fraction(date(2026, 1, 1), date(2026, 12, 31), DayCount.ACT_360),
        364.0 / 360.0,
    )


def test_thirty_360() -> None:
    assert math.isclose(
        year_fraction(date(2026, 1, 15), date(2026, 7, 15), DayCount.THIRTY_360),
        180.0 / 360.0,
    )
