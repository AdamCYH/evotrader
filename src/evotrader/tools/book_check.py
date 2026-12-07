"""The journal's share count against the broker's, per ticker.

The positions the agents read come from the journal. The journal learns of a
fill when a reconcile reads the broker's order list, and an order that filled
in the seconds before a cycle started can still be listed there as working: a
stop that fills on the opening print is the usual case. The cycle then plans
on shares that are gone, under a stop that has already fired, and nothing in
the report says so.

The broker's positions do not lag that way. This module sets the journal's
shares beside them. The caller (``agents.tools``) reconciles once more when
they differ and reports what is left, so a book that is behind the broker is
stated in the report instead of left for an agent to work out from the cash.

Shares only. An option lot is counted in contracts and has its own expiry and
assignment paths; it is not compared here.
"""

from __future__ import annotations

from typing import Any

#: Shares. The broker reports fractions to four places; anything under this is
#: rounding, not a fill.
TOLERANCE = 0.01

MATCH = "match"
MATCH_AFTER_RECONCILE = "match_after_reconcile"
MISMATCH = "mismatch"
UNAVAILABLE = "unavailable"

_EXIT_ACTIONS = {"CLOSE", "STOP_LOSS", "TAKE_PROFIT"}


def _number(raw: Any) -> float:
    try:
        return float(raw or 0.0)
    except (TypeError, ValueError):
        return 0.0


def journal_shares(lots: list[dict]) -> dict[str, float]:
    """Net shares per ticker from the journal's open share lots (long positive)."""
    held: dict[str, float] = {}
    for lot in lots or []:
        if lot.get("option_id"):
            continue
        ticker = str(lot.get("ticker") or "").upper()
        if not ticker:
            continue
        quantity = _number(lot.get("remaining_quantity") or lot.get("quantity"))
        sign = -1.0 if str(lot.get("direction") or "").upper() == "SHORT" else 1.0
        held[ticker] = held.get(ticker, 0.0) + sign * quantity
    return held


def broker_shares(positions: list[dict]) -> dict[str, float]:
    """Shares per symbol from the broker's equity positions list."""
    held: dict[str, float] = {}
    for position in positions or []:
        ticker = str(position.get("symbol") or "").upper()
        if not ticker:
            continue
        held[ticker] = held.get(ticker, 0.0) + _number(position.get("quantity"))
    return held


def differences(journal: dict[str, float], broker: dict[str, float]) -> dict[str, dict]:
    """The tickers where the two counts differ, with both counts.

    ``difference`` is broker minus journal: negative when the broker holds
    fewer shares than the journal's lots (a sale the journal has not recorded),
    positive when it holds more (a purchase it has not recorded).
    """
    out: dict[str, dict] = {}
    for ticker in sorted(set(journal) | set(broker)):
        ours, theirs = journal.get(ticker, 0.0), broker.get(ticker, 0.0)
        if abs(theirs - ours) > TOLERANCE:
            out[ticker] = {
                "journal_shares": round(ours, 4),
                "broker_shares": round(theirs, 4),
                "difference": round(theirs - ours, 4),
            }
    return out


def likely_filled_orders(diffs: dict[str, dict], resting: list[dict]) -> list[dict]:
    """Resting exit orders whose size is exactly the shares the broker no longer holds.

    A hint, not a finding: it names the order to look at first. Only the
    reconcile, reading the broker's order state, records a fill.
    """
    out: list[dict] = []
    for order in resting or []:
        ticker = str(order.get("ticker") or "").upper()
        diff = diffs.get(ticker)
        if not diff or diff["difference"] >= 0:
            continue
        if str(order.get("action") or "").upper() not in _EXIT_ACTIONS:
            continue
        if abs(_number(order.get("quantity")) + diff["difference"]) <= TOLERANCE:
            out.append(
                {
                    "order_id": order.get("order_id"),
                    "ticker": ticker,
                    "action": order.get("action"),
                    "quantity": order.get("quantity"),
                    "level": order.get("stop_price") or order.get("limit_price"),
                }
            )
    return out


def _sentence(ticker: str, diff: dict) -> str:
    gap = diff["difference"]
    return (
        f"the broker holds {diff['broker_shares']:g} {ticker}, the journal's lots "
        f"{diff['journal_shares']:g} ({abs(gap):g} {'fewer' if gap < 0 else 'more'} at the broker)"
    )


def _what_it_means(diffs: dict[str, dict]) -> str:
    """What a standing difference usually is, by its direction."""
    fewer = any(d["difference"] < 0 for d in diffs.values())
    more = any(d["difference"] > 0 for d in diffs.values())
    parts = []
    if fewer:
        parts.append(
            " Where the broker holds fewer, shares listed here may already be sold "
            "and a stop listed as resting may already have fired: usually an exit "
            "that filled moments ago and that the broker's order list does not show "
            "as filled yet. The next reconcile records it."
        )
    if more:
        parts.append(
            " Where the broker holds more, those shares have no lot here and are in "
            "no coverage count: usually a buy that filled moments ago and is not "
            "recorded yet."
        )
    return "".join(parts)


def report(
    *,
    before: dict[str, dict] | None,
    after: dict[str, dict] | None,
    reconciled_again: bool,
    resting: list[dict] | None = None,
    checked_at: str | None = None,
) -> dict:
    """The ``book_check`` block the agents read.

    ``before`` is the difference found first, ``after`` what is left once the
    caller has reconciled again (the same as ``before`` when it did not).
    ``None`` for ``before`` means the broker's positions could not be read.
    """
    if before is None:
        return {
            "status": UNAVAILABLE,
            "checked_at": checked_at,
            "note": (
                "The broker's positions could not be read: the journal's share "
                "count is not checked against the broker in this report."
            ),
        }
    if not before:
        return {"status": MATCH, "source": "broker positions", "checked_at": checked_at}
    if not after:
        return {
            "status": MATCH_AFTER_RECONCILE,
            "source": "broker positions",
            "checked_at": checked_at,
            "reconciled_again": True,
            "found": before,
            "note": (
                "The journal was behind the broker ("
                + "; ".join(_sentence(t, d) for t, d in before.items())
                + "). Reconciling again recorded the fill, and this report is the "
                "book after it. Positions, coverage and orders read earlier in "
                "this cycle are out of date."
            ),
        }
    block: dict[str, Any] = {
        "status": MISMATCH,
        "source": "broker positions",
        "checked_at": checked_at,
        "reconciled_again": reconciled_again,
        "by_ticker": after,
        "note": (
            "The journal is behind the broker: "
            + "; ".join(_sentence(t, d) for t, d in after.items())
            + ". The broker's count is the book; the lots, coverage and P&L in this "
            "report still describe the journal's count." + _what_it_means(after)
        ),
    }
    likely = likely_filled_orders(after, resting or [])
    if likely:
        block["likely_filled_orders"] = likely
    return block
