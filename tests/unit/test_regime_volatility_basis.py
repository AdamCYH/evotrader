"""The regime's volatility test can rank the ATR as a share of price.

Step 1 of the regime ranks the current ATR among its last 60 values to ask
"is volatility high for this instrument?". The ATR is in price units, so it
follows the price. Two made-up instruments show both ways that goes wrong:

- one falls from 400 to about 80 while its daily range grows from 4% to 10% of
  price: the ATR in dollars shrinks, the rank reads low, and the most volatile
  weeks it has had are not "high volatility";
- one climbs from 100 to about 250 with a steady 3% daily range: the ATR in
  dollars grows with the price and the rank reads high on nothing but the rise.

``volatility_normalised_by_close`` ranks ATR / close instead. An algorithm
version opts in with ``composite.regime_volatility_normalised_by_close``.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from evotrader.indicators.regime import detect_regime_rule_based

BARS = 120


def _instrument(start: float, end: float, range_from: float, range_to: float):
    """Daily bars from *start* to *end*, the day's range a growing share of price."""
    close = pd.Series(np.geomspace(start, end, BARS))
    share = pd.Series(np.linspace(range_from, range_to, BARS))
    high = close * (1 + share / 2)
    low = close * (1 - share / 2)
    volume = pd.Series(np.full(BARS, 1_000_000.0))
    return close, high, low, volume


FALLING = _instrument(400.0, 80.0, 0.04, 0.10)
RISING = _instrument(100.0, 250.0, 0.03, 0.03)


class TestAFallingInstrument:
    def test_in_price_units_its_most_volatile_weeks_rank_low(self) -> None:
        regime = detect_regime_rule_based(*FALLING)
        assert regime.volatility_percentile < 25.0

    def test_as_a_share_of_price_they_rank_high(self) -> None:
        regime = detect_regime_rule_based(*FALLING, volatility_normalised_by_close=True)
        assert regime.volatility_percentile >= 75.0

    def test_the_reasoning_names_the_basis(self) -> None:
        regime = detect_regime_rule_based(*FALLING, volatility_normalised_by_close=True)
        assert "High vol (ATR" in regime.reasoning and "% of price" in regime.reasoning
        assert regime.regime.value == "trending_bear", "a volatile trend keeps its trend"


class TestARisingInstrument:
    def test_in_price_units_the_rise_alone_reads_as_high_volatility(self) -> None:
        regime = detect_regime_rule_based(*RISING)
        assert regime.volatility_percentile >= 75.0

    def test_as_a_share_of_price_a_steady_range_is_not_high(self) -> None:
        regime = detect_regime_rule_based(*RISING, volatility_normalised_by_close=True)
        assert regime.volatility_percentile < 75.0


class TestItIsOptIn:
    def test_off_by_default(self) -> None:
        default = detect_regime_rule_based(*FALLING)
        explicit = detect_regime_rule_based(*FALLING, volatility_normalised_by_close=False)
        assert default.volatility_percentile == explicit.volatility_percentile
        assert default.reasoning == explicit.reasoning

    def test_it_composes_with_completed_bars(self) -> None:
        both = detect_regime_rule_based(
            *FALLING, volatility_on_completed_bars=True, volatility_normalised_by_close=True
        )
        assert both.volatility_percentile >= 75.0

    def test_compute_indicators_passes_it_on(self) -> None:
        from evotrader.agents.tools import compute_indicators

        close, high, low, volume = FALLING
        candles = json.dumps(
            [
                {"open": c, "high": h, "low": lo, "close": c, "volume": v}
                for c, h, lo, v in zip(close, high, low, volume, strict=True)
            ]
        )
        off = compute_indicators(candles)["regime"]["volatility_percentile"]
        on = compute_indicators(candles, regime_volatility_normalised_by_close=True)["regime"][
            "volatility_percentile"
        ]
        assert off < 25.0 and on >= 75.0

    def test_the_live_tool_reads_the_active_versions_setting(self, monkeypatch) -> None:
        from types import SimpleNamespace

        from evotrader.agents import tools

        def registry(composite: dict):
            return SimpleNamespace(load_parameters=lambda: {"composite": composite})

        monkeypatch.setattr(tools, "_algo_registry", registry({}))
        assert tools._regime_volatility_normalised_by_close() is False
        monkeypatch.setattr(
            tools, "_algo_registry", registry({"regime_volatility_normalised_by_close": True})
        )
        assert tools._regime_volatility_normalised_by_close() is True


class TestTheBacktestClassifiesTheSameWay:
    def test_the_runner_reads_the_versions_setting(self, tmp_path) -> None:
        from evotrader.backtest.runner import normalises_regime_volatility

        for name, composite in (
            ("v_off", {}),
            ("v_on", {"regime_volatility_normalised_by_close": True}),
        ):
            folder = tmp_path / name
            folder.mkdir()
            (folder / "config.yaml").write_text(json.dumps({"composite": composite}))
        assert normalises_regime_volatility("v_off", tmp_path) is False
        assert normalises_regime_volatility("v_on", tmp_path) is True
        assert normalises_regime_volatility("v_missing", tmp_path) is False

    def test_the_builder_hands_it_to_the_regime(self, monkeypatch) -> None:
        from evotrader.backtest import snapshot_builder
        from evotrader.backtest.snapshot_builder import SnapshotBuilder

        days = pd.bdate_range("2026-01-05", periods=BARS, tz="UTC")
        close, high, low, volume = FALLING
        daily = pd.DataFrame(
            {
                "open": close.values,
                "high": high.values,
                "low": low.values,
                "close": close.values,
                "volume": volume.values,
            },
            index=days,
        )
        last = days[-1]
        stamps = [
            last + pd.Timedelta(hours=14, minutes=30) + pd.Timedelta(hours=h) for h in range(3)
        ]
        price = float(close.iloc[-1])
        intraday = pd.DataFrame(
            {
                "open": price,
                "high": price * 1.01,
                "low": price * 0.99,
                "close": price,
                "volume": 10_000.0,
            },
            index=pd.DatetimeIndex(stamps),
        )
        seen: list[bool] = []
        real = snapshot_builder.detect_regime_rule_based

        def spy(*args, **kwargs):
            seen.append(bool(kwargs.get("volatility_normalised_by_close")))
            return real(*args, **kwargs)

        monkeypatch.setattr(snapshot_builder, "detect_regime_rule_based", spy)
        list(SnapshotBuilder(intraday, daily, "T").iter_snapshots())
        list(
            SnapshotBuilder(
                intraday, daily, "T", regime_volatility_normalised_by_close=True
            ).iter_snapshots()
        )
        assert seen and set(seen) == {False, True}
        assert seen[0] is False and seen[-1] is True


@pytest.mark.parametrize("flag", [False, True])
def test_too_little_history_is_still_range_bound(flag: bool) -> None:
    close, high, low, volume = (s.head(30) for s in FALLING)
    regime = detect_regime_rule_based(close, high, low, volume, volatility_normalised_by_close=flag)
    assert regime.regime.value == "range_bound"
