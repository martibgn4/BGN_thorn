"""ICE Brent futures and options contract specifications.

Brent futures (ICE Brent Crude, code "B"): cash-settled against the ICE Brent Index.
Last trade day: last business day of the second month preceding the contract month.
Options on Brent (code "BUL"): expire 3 business days before the underlying future's last
trade day.
"""

from __future__ import annotations

import calendar as _stdcal
from dataclasses import dataclass
from datetime import date, timedelta

from ...core.calendars import BusinessCalendar


@dataclass(frozen=True)
class BrentFutureSpec:
    contract_month: str
    last_trade_date: date
    settlement_date: date


def parse_contract_month(contract_month: str) -> tuple[int, int]:
    """Accept 'YYYY-MM' or 'YYYYMM' or 'MMMYY' (e.g. 'JAN26'). Returns (year, month)."""
    s = contract_month.strip().upper()
    if "-" in s:
        y, m = s.split("-")
        return int(y), int(m)
    if len(s) == 6 and s.isdigit():
        return int(s[:4]), int(s[4:])
    if len(s) == 5:
        month_map = {m: i for i, m in enumerate(
            ["JAN", "FEB", "MAR", "APR", "MAY", "JUN",
             "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], start=1)}
        if s[:3] in month_map:
            return 2000 + int(s[3:]), month_map[s[:3]]
    raise ValueError(f"unrecognized contract month: {contract_month!r}")


def brent_future_last_trade(contract_month: str, calendar: BusinessCalendar) -> date:
    year, month = parse_contract_month(contract_month)
    prior_month = month - 2
    prior_year = year
    while prior_month <= 0:
        prior_month += 12
        prior_year -= 1
    last_day = _stdcal.monthrange(prior_year, prior_month)[1]
    candidate = date(prior_year, prior_month, last_day)
    while not calendar.is_business_day(candidate):
        candidate -= timedelta(days=1)
    return candidate


def brent_option_expiry(contract_month: str, calendar: BusinessCalendar) -> date:
    return calendar.add_business_days(brent_future_last_trade(contract_month, calendar), -3)


def brent_future_spec(contract_month: str, calendar: BusinessCalendar) -> BrentFutureSpec:
    ltd = brent_future_last_trade(contract_month, calendar)
    return BrentFutureSpec(
        contract_month=contract_month,
        last_trade_date=ltd,
        settlement_date=calendar.add_business_days(ltd, 1),
    )
