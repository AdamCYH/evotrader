"""An equity order that arrives without its symbol is completed or refused by the gate.

The broker's order tool requires ``symbol``. The executor sometimes leaves it
out; the broker's schema check then rejects the call and a protective order
waits for the retry. A sell while one ticker's shares are held has one
reading, so the gate fills it in. Anything else is refused with the fix before
it reaches the broker. A buy is never guessed.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from evotrader import paths
from evotrader.agents import tools
from evotrader.agents.factory import create_execution_agent
from evotrader.callbacks.order_symbol import resolve_missing_symbol
from evotrader.config import AppConfig

SELL = {"side": "sell", "quantity": "2", "type": "limit", "limit_price": "37.15"}


class TestTheRule:
    def test_an_order_with_its_symbol_is_left_alone(self) -> None:
        outcome = resolve_missing_symbol({**SELL, "symbol": "T"}, ["T"])
        assert outcome.symbol is None and outcome.refusal is None

    def test_a_sell_with_one_ticker_held_means_that_ticker(self) -> None:
        outcome = resolve_missing_symbol(SELL, ["t"])
        assert outcome.symbol == "T" and "only shares held" in outcome.why

    def test_the_wrong_field_name_is_read(self) -> None:
        outcome = resolve_missing_symbol({**SELL, "ticker": "t"}, ["U", "V"])
        assert outcome.symbol == "T"

    def test_a_sell_with_two_tickers_held_is_refused_with_both(self) -> None:
        outcome = resolve_missing_symbol(SELL, ["U", "T"])
        assert outcome.symbol is None
        assert "T, U" in outcome.refusal and "identical order" in outcome.refusal

    def test_a_sell_with_nothing_held_is_refused(self) -> None:
        outcome = resolve_missing_symbol(SELL, [])
        assert outcome.symbol is None and "no 'symbol'" in outcome.refusal

    def test_a_buy_is_never_guessed(self) -> None:
        outcome = resolve_missing_symbol({**SELL, "side": "buy"}, ["T"])
        assert outcome.symbol is None
        assert "the order you reviewed" in outcome.refusal

    def test_an_empty_symbol_counts_as_missing(self) -> None:
        assert resolve_missing_symbol({**SELL, "symbol": " "}, ["T"]).symbol == "T"


class TestTheGate:
    """The executor's callbacks, built as the app builds them."""

    def _agent(self, tmp_path: Path, monkeypatch, lots: list[dict]):
        shutil.copytree(paths.project_root() / "starter_data", tmp_path / "data")
        config = AppConfig(data_dir=tmp_path / "data")
        from evotrader.web import server

        monkeypatch.setattr(server, "check_interactive_approval", AsyncMock(return_value=None))
        journal = AsyncMock()
        journal.get_open_trades.return_value = lots
        monkeypatch.setattr(tools, "_journal", journal)
        return create_execution_agent(config)

    @staticmethod
    def _tool() -> MagicMock:
        tool = MagicMock()
        tool.name = "place_equity_order"
        return tool

    async def test_a_sell_is_completed_and_the_response_says_so(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        lots = [{"ticker": "SPY", "direction": "LONG", "quantity": 2.0, "remaining_quantity": 2.0}]
        agent = self._agent(tmp_path, monkeypatch, lots)
        args = dict(SELL, price=500.0)
        context = SimpleNamespace(function_call_id="call-1")
        verdict = await agent.before_tool_callback(
            tool=self._tool(), args=args, tool_context=context
        )
        assert args["symbol"] == "SPY", "the order that goes on is complete"
        assert (verdict or {}).get("action") != "ORDER_WITHOUT_SYMBOL"
        response = await agent.after_tool_callback(
            tool=self._tool(), args=args, tool_context=context, tool_response={"content": []}
        )
        assert "symbol completed as SPY" in response["gate_note"]
        again = await agent.after_tool_callback(
            tool=self._tool(), args=args, tool_context=context, tool_response={"content": []}
        )
        assert "gate_note" not in again, "one note per completed call"

    async def test_a_buy_without_a_symbol_never_reaches_the_broker(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        lots = [{"ticker": "SPY", "direction": "LONG", "quantity": 2.0, "remaining_quantity": 2.0}]
        agent = self._agent(tmp_path, monkeypatch, lots)
        args = {"side": "buy", "quantity": "2", "type": "limit", "limit_price": "500"}
        verdict = await agent.before_tool_callback(
            tool=self._tool(), args=args, tool_context=MagicMock()
        )
        assert verdict["allowed"] is False and verdict["action"] == "ORDER_WITHOUT_SYMBOL"
        assert verdict["retryable"] is True and "symbol" in verdict["fix"]
        assert "symbol" not in args

    async def test_an_option_lot_is_not_shares_held(self, tmp_path: Path, monkeypatch) -> None:
        lots = [{"ticker": "SPY", "direction": "LONG", "quantity": 1.0, "option_id": "o-1"}]
        agent = self._agent(tmp_path, monkeypatch, lots)
        args = dict(SELL)
        verdict = await agent.before_tool_callback(
            tool=self._tool(), args=args, tool_context=MagicMock()
        )
        assert verdict["action"] == "ORDER_WITHOUT_SYMBOL" and "symbol" not in args

    async def test_an_order_with_its_symbol_passes_untouched(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        agent = self._agent(tmp_path, monkeypatch, [])
        args = dict(SELL, symbol="SPY", price=500.0)
        before = dict(args)
        verdict = await agent.before_tool_callback(
            tool=self._tool(), args=args, tool_context=MagicMock()
        )
        assert (verdict or {}).get("action") != "ORDER_WITHOUT_SYMBOL"
        assert args["symbol"] == before["symbol"]
