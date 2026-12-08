"""The drawdown limit can be measured from a date the constitution names.

The limit halts new entries when the account is a set share under its highest
recorded value. Measured from the first record, an old peak holds the floor
where it was for good: an account that has fallen most of the way to it sizes
every position on the few dollars left above the floor, however long ago the
peak was. ``risk_limits.drawdown_measured_from`` starts a new run: the same
percentage, measured from the highest value recorded on or after that date.

Made-up account: $6,000 in March, $4,600 at the start of June, $4,400 at the
broker now, a 25% limit. From the first record the floor is 4,500 and entries
halt. From 1 June the peak is 4,600, the floor 3,450 and the room 950.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio

from evotrader.agents import tools
from evotrader.config import _load_constitution
from evotrader.db.connection import Database
from evotrader.db.metrics import MetricsStore
from evotrader.models.portfolio import DailyMetrics

OLD_PEAK, NEW_PEAK, NOW_VALUE = 6000.0, 4600.0, 4400.0
SINCE = "2026-06-01"
RECORD = [
    ("2026-03-10", 5800.0),
    ("2026-03-20", OLD_PEAK),
    ("2026-05-29", 4700.0),
    ("2026-06-01", NEW_PEAK),
    ("2026-06-02", 4450.0),
]


@pytest_asyncio.fixture
async def metrics_store(tmp_path: Path):
    db = Database(tmp_path / "test.db")
    await db.initialize()
    store = MetricsStore(db)
    for day, value in RECORD:
        await store.save_daily_metrics(
            DailyMetrics(
                date=day,
                portfolio_value=value,
                cash_balance=value,
                daily_pnl=0.0,
                daily_return_pct=0.0,
                cumulative_return=0.0,
            )
        )
    yield store
    await db.close()


class TestTheRecordedPeak:
    async def test_without_a_date_it_is_the_highest_value_on_record(self, metrics_store) -> None:
        assert await metrics_store.get_peak_portfolio_value() == OLD_PEAK

    async def test_from_a_date_it_is_the_highest_value_since(self, metrics_store) -> None:
        assert await metrics_store.get_peak_portfolio_value(since=SINCE) == NEW_PEAK

    async def test_the_named_day_itself_counts(self, metrics_store) -> None:
        assert await metrics_store.get_peak_portfolio_value(since="2026-03-20") == OLD_PEAK

    async def test_a_date_object_reads_the_same(self, metrics_store) -> None:
        assert await metrics_store.get_peak_portfolio_value(since=date(2026, 6, 1)) == NEW_PEAK

    async def test_a_date_after_every_record_has_no_peak_yet(self, metrics_store) -> None:
        assert await metrics_store.get_peak_portfolio_value(since="2026-07-01") == 0.0


class TestTheConstitution:
    def test_unset_by_default(self, update_data_yaml) -> None:
        limits = _load_constitution(update_data_yaml("constitution.yaml", {})).risk_limits
        assert limits.drawdown_measured_from is None

    @pytest.mark.parametrize("written", [SINCE, date(2026, 6, 1)])
    def test_a_date_is_kept_as_text(self, update_data_yaml, written) -> None:
        """Quoted or not in the YAML (unquoted, YAML hands over a date object)."""
        data_dir = update_data_yaml(
            "constitution.yaml", {"risk_limits": {"drawdown_measured_from": written}}
        )
        assert _load_constitution(data_dir).risk_limits.drawdown_measured_from == SINCE

    def test_the_agents_are_shown_it(self, update_data_yaml) -> None:
        """The constitution goes into the agents' prompt as JSON, which has no
        date type: a date object there stopped the agents from being built."""
        data_dir = update_data_yaml(
            "constitution.yaml", {"risk_limits": {"drawdown_measured_from": date(2026, 6, 1)}}
        )
        shown = json.dumps(_load_constitution(data_dir).to_llm_display_dict())
        assert SINCE in shown

    def test_anything_else_is_refused_at_startup(self, update_data_yaml) -> None:
        data_dir = update_data_yaml(
            "constitution.yaml", {"risk_limits": {"drawdown_measured_from": "last summer"}}
        )
        with pytest.raises(Exception, match="drawdown_measured_from"):
            _load_constitution(data_dir)


def _broker(total_value: float):
    async def mcp(tool_name, arguments):
        if tool_name == "get_accounts":
            return {"data": {"accounts": [{"account_number": "A1", "agentic_allowed": True}]}}
        if tool_name == "get_portfolio":
            return {"data": {"cash": 1000.0, "total_value": total_value, "buying_power": 1000.0}}
        return None

    return mcp


@pytest.fixture
def account(monkeypatch, update_data_yaml):
    """The tools module on the made-up account; returns a function that sets the date."""
    from evotrader.tools import market_hours

    journal = AsyncMock()
    journal.get_today_pnl.return_value = 0.0
    journal.get_pnl.return_value = 0.0
    journal.get_session_consecutive_losses.return_value = 0
    journal.get_trade_count_today.return_value = 0
    journal.get_open_trades.return_value = []
    journal.get_pending_orders.return_value = []
    journal.get_last_loss_timestamp.return_value = None
    metrics = AsyncMock()

    async def peak(since=None):
        return NEW_PEAK if since else OLD_PEAK

    metrics.get_peak_portfolio_value.side_effect = peak
    metrics.get_latest_metrics.return_value = [SimpleNamespace(portfolio_value=NOW_VALUE)]
    monkeypatch.setattr(tools, "_journal", journal)
    monkeypatch.setattr(tools, "_metrics", metrics)
    monkeypatch.setattr(tools, "_open_positions_cache", None)
    monkeypatch.setattr(tools, "_call_mcp_tool", _broker(NOW_VALUE))
    monkeypatch.setattr(
        market_hours, "get_current_session", lambda **_k: market_hours.MarketSession.REGULAR
    )

    def measured_from(since: str | None):
        limits = {"max_drawdown_pct": 25, "drawdown_measured_from": since}
        data_dir = update_data_yaml(
            "constitution.yaml",
            {"risk_limits": limits, "trading_rules": {"allowed_tickers": ["T"]}},
        )
        monkeypatch.setattr(
            tools,
            "_config",
            SimpleNamespace(constitution=_load_constitution(data_dir), data_dir=data_dir),
        )
        return metrics

    return measured_from


class TestTheLimitIsMeasuredFromIt:
    async def test_from_the_first_record_the_old_peak_halts_entries(self, account) -> None:
        account(None)
        rails = (await tools.get_open_positions())["account_rails"]
        assert rails["peak_value"] == OLD_PEAK and rails["peak_since"] is None
        assert rails["drawdown_floor_usd"] == 4500.0 and rails["drawdown_halt"] is True

    async def test_from_the_date_the_same_limit_has_room(self, account) -> None:
        metrics = account(SINCE)
        rails = (await tools.get_open_positions())["account_rails"]
        metrics.get_peak_portfolio_value.assert_awaited_with(since=SINCE)
        assert rails["peak_value"] == NEW_PEAK and rails["peak_since"] == SINCE
        assert rails["max_drawdown_pct"] == 25.0
        assert rails["drawdown_floor_usd"] == 3450.0
        assert rails["drawdown_headroom_usd"] == 950.0
        assert rails["drawdown_halt"] is False and rails["entries_blocked"] is False

    async def test_the_risk_tool_reads_the_same_peak(self, account) -> None:
        account(SINCE)
        out = await tools.check_risk_limits("T", "LONG", 2, 100.0, action="OPEN")
        assert not [v for v in out["violations"] if "DRAWDOWN HALT" in v]
        assert out["context"]["account_rails"]["peak_since"] == SINCE

    async def test_a_new_high_after_the_date_raises_the_floor(self, account, monkeypatch) -> None:
        """The limit trails: at 5,000 the peak is 5,000 and the floor 3,750."""
        account(SINCE)
        monkeypatch.setattr(tools, "_call_mcp_tool", _broker(5000.0))
        rails = (await tools.get_open_positions())["account_rails"]
        assert rails["peak_value"] == 5000.0 and rails["drawdown_floor_usd"] == 3750.0

    async def test_a_date_with_no_record_yet_starts_at_the_value_now(self, account) -> None:
        metrics = account("2026-07-01")

        async def nothing_yet(since=None):
            return 0.0

        metrics.get_peak_portfolio_value.side_effect = nothing_yet
        rails = (await tools.get_open_positions())["account_rails"]
        assert rails["peak_value"] == NOW_VALUE and rails["drawdown_pct"] == 0.0
        assert rails["drawdown_floor_usd"] == 3300.0
