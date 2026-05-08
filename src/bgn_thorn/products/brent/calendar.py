"""Brent expiry calendar (UK/ICE business days, simplified)."""

from __future__ import annotations

from datetime import date

from ...core.calendars import BusinessCalendar
from .contract_specs import brent_future_last_trade, brent_option_expiry


class BrentCalendar(BusinessCalendar):
    """Business calendar for ICE Brent. Subclass and add holidays as needed."""

    def future_expiry(self, contract_month: str) -> date:
        return brent_future_last_trade(contract_month, self)

    def option_expiry(self, contract_month: str) -> date:
        return brent_option_expiry(contract_month, self)
