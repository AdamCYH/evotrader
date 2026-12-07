"""The journal's share count is checked against the broker's positions.

A stop that fills on the opening print can still be listed by the broker as a
working order when the cycle reconciles a few seconds later. The journal then
holds shares that are gone, the report says the stop is resting, and the
agents plan on both. The broker's positions already show the sale.

Made-up book: the journal holds 12 shares of T in two lots under a resting
stop for 8 and one for 4; the 8-share stop has filled, so the broker holds 4.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from evotrader.agents import tools
from evotrader.tools import book_check as bc

LOTS = [
    {"id": 1, "ticker": "T", "direction": "LONG", "quantity": 8.0, "remaining_quantity": 8.0},
    {"id": 2, "ticker": "T", "direction": "LONG", "quantity": 4.0, "remaining_quantity": 4.0},
]
AFTER_THE_FILL = [LOTS[1]]


def _order(order_id: str, action: str, quantity: float, stop: float) -> dict:
    return {
        "order_id": order_id,
        "created_at": "2026-03-02T15:00:00+00:00",
        "trade_json": json.dumps(
            {
                "ticker": "T",
                "action": action,
                "direction": "LONG",
                "quantity": quantity,
                "order_type": "stop_market",
                "stop_price": stop,
                "time_in_force": "gtc",
            }
        ),
    }


RESTING = [_order("stop-8", "STOP_LOSS", 8.0, 30.0), _order("stop-4", "STOP_LOSS", 4.0, 28.0)]


class TestTheComparison:
    def test_the_same_count_is_a_match(self) -> None:
        assert bc.differences(bc.journal_shares(LOTS), {"T": 12.0}) == {}

    def test_lots_of_one_ticker_are_summed(self) -> None:
        assert bc.journal_shares(LOTS) == {"T": 12.0}

    def test_a_partly_closed_lot_counts_what_is_left(self) -> None:
        lot = {"ticker": "T", "direction": "LONG", "quantity": 8.0, "remaining_quantity": 3.0}
        assert bc.journal_shares([lot]) == {"T": 3.0}

    def test_an_option_lot_is_not_a_share_count(self) -> None:
        lot = {"ticker": "T", "direction": "LONG", "quantity": 1.0, "option_id": "o-1"}
        assert bc.journal_shares([lot]) == {}

    def test_fewer_shares_at_the_broker_is_a_negative_difference(self) -> None:
        diff = bc.differences({"T": 12.0}, {"T": 4.0})
        assert diff == {"T": {"journal_shares": 12.0, "broker_shares": 4.0, "difference": -8.0}}

    def test_a_ticker_only_one_side_holds_is_a_difference(self) -> None:
        assert bc.differences({"T": 4.0}, {})["T"]["difference"] == -4.0
        assert bc.differences({}, {"U": 3.0})["U"]["difference"] == 3.0

    def test_rounding_is_not_a_difference(self) -> None:
        assert bc.differences({"T": 4.0}, {"T": 4.0004}) == {}

    def test_the_broker_list_is_read_by_symbol(self) -> None:
        positions = [{"symbol": "t", "quantity": "4.0000"}, {"symbol": "U", "quantity": "0"}]
        assert bc.broker_shares(positions) == {"T": 4.0, "U": 0.0}


class TestTheReport:
    def test_a_match_says_only_that(self) -> None:
        block = bc.report(before={}, after={}, reconciled_again=False, checked_at="now")
        assert block == {"status": "match", "source": "broker positions", "checked_at": "now"}

    def test_an_unread_broker_is_not_a_match(self) -> None:
        block = bc.report(before=None, after=None, reconciled_again=False)
        assert block["status"] == "unavailable" and "not checked" in block["note"]

    def test_a_fill_the_second_pass_recorded(self) -> None:
        before = bc.differences({"T": 12.0}, {"T": 4.0})
        block = bc.report(before=before, after={}, reconciled_again=True)
        assert block["status"] == "match_after_reconcile"
        assert block["found"] == before
        assert "out of date" in block["note"] and "8 fewer" in block["note"]

    def test_what_is_left_names_the_brokers_count_and_the_likely_order(self) -> None:
        diff = bc.differences({"T": 12.0}, {"T": 4.0})
        resting = [tools._pending_order_view(row) for row in RESTING]
        block = bc.report(before=diff, after=diff, reconciled_again=True, resting=resting)
        assert block["status"] == "mismatch"
        assert block["by_ticker"]["T"]["broker_shares"] == 4.0
        assert "the broker holds 4 T, the journal's lots 12" in block["note"]
        assert "may already be sold" in block["note"] and "a buy that" not in block["note"]
        assert [o["order_id"] for o in block["likely_filled_orders"]] == ["stop-8"]
        assert block["likely_filled_orders"][0]["level"] == 30.0

    def test_more_shares_at_the_broker_names_no_exit_order(self) -> None:
        diff = bc.differences({"T": 4.0}, {"T": 12.0})
        resting = [tools._pending_order_view(row) for row in RESTING]
        block = bc.report(before=diff, after=diff, reconciled_again=True, resting=resting)
        assert "likely_filled_orders" not in block and "8 more at the broker" in block["note"]
        assert "a buy that filled moments ago" in block["note"]
        assert "may already be sold" not in block["note"], "nothing was sold"


def _broker(shares: float | None, *, total_value: float = 5000.0):
    """A broker holding *shares* of T; ``None``: it does not answer about positions."""
    calls: list[str] = []

    async def mcp(tool_name, arguments):
        calls.append(tool_name)
        if tool_name == "get_accounts":
            return {"data": {"accounts": [{"account_number": "A1", "agentic_allowed": True}]}}
        if tool_name == "get_portfolio":
            return {"data": {"cash": 1000.0, "total_value": total_value, "buying_power": 1000.0}}
        if tool_name == "get_equity_positions":
            if shares is None:
                return None
            held = [{"symbol": "T", "quantity": f"{shares:.4f}"}] if shares else []
            return {"data": {"positions": held}}
        return None

    mcp.calls = calls
    return mcp


@pytest.fixture
def book(monkeypatch):
    """The tools module on a journal that holds 12 T under two resting stops."""
    journal = AsyncMock()
    journal.get_open_trades.return_value = list(LOTS)
    journal.get_pending_orders.return_value = list(RESTING)
    monkeypatch.setattr(tools, "_journal", journal)
    monkeypatch.setattr(tools, "_config", None)
    monkeypatch.setattr(tools, "_db", None)
    monkeypatch.setattr(tools, "_sim_proxy", None)
    monkeypatch.setattr(tools, "_open_positions_cache", None)
    monkeypatch.setattr(tools, "_book_check_reconciled_at", float("-inf"))
    monkeypatch.setattr(tools, "_add_last_protective_cancel", AsyncMock())
    reconcile = AsyncMock(return_value={})
    monkeypatch.setattr(tools, "reconcile_pending_orders", reconcile)
    return SimpleNamespace(journal=journal, reconcile=reconcile, patch=monkeypatch)


class TestThePositionsReport:
    async def test_a_book_that_agrees_is_not_reconciled_again(self, book) -> None:
        book.patch.setattr(tools, "_call_mcp_tool", _broker(12.0))
        out = await tools.get_open_positions()
        assert out["book_check"]["status"] == "match"
        book.reconcile.assert_not_awaited()

    async def test_a_fill_the_start_of_the_cycle_missed_is_recorded_first(self, book) -> None:
        """The broker holds 4, the journal 12. The second reconcile records the
        8-share stop as filled, and the report is the book after it."""

        async def records_the_fill():
            book.journal.get_open_trades.return_value = list(AFTER_THE_FILL)
            book.journal.get_pending_orders.return_value = [RESTING[1]]
            return {"reconciled_count": 1}

        book.reconcile.side_effect = records_the_fill
        book.patch.setattr(tools, "_call_mcp_tool", _broker(4.0))
        out = await tools.get_open_positions()
        check = out["book_check"]
        assert check["status"] == "match_after_reconcile"
        assert check["found"]["T"]["difference"] == -8.0
        assert [lot["id"] for lot in out["positions"]] == [2], "the report is the book after it"
        coverage = out["protective_coverage"]["T"]
        assert coverage["held_qty"] == 4.0 and coverage["status"] == "full"
        book.reconcile.assert_awaited_once()

    async def test_a_broker_order_list_that_lags_leaves_a_stated_mismatch(self, book) -> None:
        """The order list still shows the stop as working, so the reconcile
        records nothing. The report says the broker holds 4 and which order to
        look at, instead of 12 held under full cover and nothing else."""
        book.patch.setattr(tools, "_call_mcp_tool", _broker(4.0))
        out = await tools.get_open_positions()
        check = out["book_check"]
        assert check["status"] == "mismatch" and check["reconciled_again"] is True
        assert check["by_ticker"]["T"] == {
            "journal_shares": 12.0,
            "broker_shares": 4.0,
            "difference": -8.0,
        }
        assert [o["order_id"] for o in check["likely_filled_orders"]] == ["stop-8"]
        assert out["protective_coverage"]["T"]["held_qty"] == 12.0, "the journal's count, as said"

    async def test_one_cycle_shares_one_extra_reconcile(self, book) -> None:
        book.patch.setattr(tools, "_call_mcp_tool", _broker(4.0))
        await tools.get_open_positions()
        book.patch.setattr(tools, "_open_positions_cache", None)
        again = await tools.get_open_positions()
        assert again["book_check"]["status"] == "mismatch"
        assert again["book_check"]["reconciled_again"] is False
        book.reconcile.assert_awaited_once()

    async def test_a_broker_that_does_not_answer_is_said_not_assumed(self, book) -> None:
        book.patch.setattr(tools, "_call_mcp_tool", _broker(None))
        out = await tools.get_open_positions()
        assert out["book_check"]["status"] == "unavailable"
        assert len(out["positions"]) == 2
        book.reconcile.assert_not_awaited()

    async def test_a_slow_broker_does_not_hold_the_report(self, book) -> None:
        import asyncio

        answer = _broker(4.0)
        release = asyncio.Event()

        async def slow(tool_name, arguments):
            if tool_name == "get_equity_positions":
                await release.wait()
            return await answer(tool_name, arguments)

        book.patch.setattr(tools, "_call_mcp_tool", slow)
        book.patch.setattr(tools, "_BOOK_CHECK_TIMEOUT_S", 0.05)
        out = await tools.get_open_positions()
        release.set()
        await asyncio.sleep(0)
        assert out["book_check"]["status"] == "unavailable"

    async def test_a_reconcile_that_fails_still_reports(self, book) -> None:
        book.reconcile.side_effect = RuntimeError("broker down")
        book.patch.setattr(tools, "_call_mcp_tool", _broker(4.0))
        out = await tools.get_open_positions()
        assert out["book_check"]["status"] == "mismatch"

    async def test_the_practice_broker_settles_through_its_own_path(self, book) -> None:
        fills = AsyncMock(return_value={})
        book.patch.setattr(tools, "check_and_journal_pending_fills", fills)
        proxy = SimpleNamespace(INTERCEPTED_TOOLS=())
        book.patch.setattr(tools, "_sim_proxy", proxy)
        book.patch.setattr(tools, "_call_mcp_tool", _broker(4.0))
        await tools.get_open_positions()
        fills.assert_awaited_once()
        book.reconcile.assert_not_awaited()
