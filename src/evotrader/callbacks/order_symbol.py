"""An equity order that arrives without its symbol.

The broker's order tool requires ``symbol``. The executor leaves it out now
and then, in the record so far always on a sell: the broker's schema check
answers "missing properties: symbol", the order is sent again, and a
protective stop or a take-profit waits for the second attempt. Once the
confusing answer was followed by a reach for a different order tool.

When the order can only mean one instrument the gate fills the symbol in,
before any other check, so the rest of the gate reads a complete order.
Otherwise it refuses with the one line that fixes it, before the order
reaches the broker.

Only a sell is completed. The agents sell only shares they hold, so with
shares of one ticker held a sell without a symbol has one reading. A buy is
new risk and is never guessed: it is refused with the fix.
"""

from __future__ import annotations

from typing import NamedTuple


class SymbolOutcome(NamedTuple):
    """What to do with an equity order's symbol."""

    #: The symbol to fill in, or None.
    symbol: str | None = None
    #: Why that symbol, for the log and the tool's response.
    why: str = ""
    #: The refusal to return instead, or None.
    refusal: str | None = None


def _text(raw: object) -> str:
    return str(raw or "").strip().upper()


def resolve_missing_symbol(args: dict, held_tickers: list[str]) -> SymbolOutcome:
    """The symbol an equity order without one must mean, or the refusal.

    ``held_tickers`` are the tickers the account holds shares of. An order
    that already names its symbol comes back untouched (an empty outcome).
    """
    if _text(args.get("symbol")):
        return SymbolOutcome()
    named = _text(args.get("ticker"))
    if named:
        return SymbolOutcome(named, "the order named it as 'ticker'")
    held = sorted({_text(t) for t in held_tickers} - {""})
    if _text(args.get("side")) == "SELL" and len(held) == 1:
        return SymbolOutcome(held[0], "a sell, and the only shares held")
    if _text(args.get("side")) == "SELL" and held:
        hint = f"one of {', '.join(held)} (the shares held)"
    else:
        hint = "the ticker of the order you reviewed"
    return SymbolOutcome(
        refusal=(
            f"The order has no 'symbol'. Resubmit the identical order with symbol set to {hint}."
        )
    )
