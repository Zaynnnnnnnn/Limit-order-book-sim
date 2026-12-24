from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

from ..matching_engine import MatchingEngine
from ..types import Cancel, Limit, Market, Side, Trade

MM_PREFIX = "mm_"


@dataclass
class MMConfig:
    base_spread: int = 2           # ticks from mid
    inventory_skew: float = 0.2    # ticks of quote shift per unit of inventory
    order_size: int = 10
    max_inventory: int = 200
    refresh_ticks: int = 2         # refresh quotes if they drift this far from target
    post_only: bool = True         # never let a quote cross the book and take liquidity


def is_mm_order(order_id: str) -> bool:
    return order_id.startswith(MM_PREFIX)


class MarketMaker:
    """
    Inventory-aware market maker: one bid, one ask.

    Accounting rule (single source of truth): the simulator feeds EVERY trade the engine
    produces, from any source, into on_trade(). The maker works out whether it bought or
    sold from the trade itself (taker_side + which order ids are its own), so no fill can be
    missed whether it was passive, aggressive, partial, or part of the end-of-run flatten.
    """

    def __init__(self, engine: MatchingEngine, cfg: MMConfig):
        self.engine = engine
        self.cfg = cfg
        self.inventory = 0
        self.cash = 0
        self.bid_id: Optional[str] = None
        self.ask_id: Optional[str] = None
        self.bid_price: Optional[int] = None
        self.ask_price: Optional[int] = None

    # ---- accounting ------------------------------------------------------------------
    def mark_to_market(self, mid: int) -> float:
        return self.cash + self.inventory * mid

    def on_trade(self, trade: Trade) -> Optional[Side]:
        """Update inventory/cash. Returns the side the MM traded (BUY/SELL) or None."""
        maker_mine = is_mm_order(trade.maker_order_id)
        taker_mine = is_mm_order(trade.taker_order_id)
        if maker_mine == taker_mine:
            return None   # not ours, or a self-trade (nets to zero; we avoid creating these)

        mm_side = trade.taker_side if taker_mine else trade.taker_side.opp
        if mm_side == Side.BUY:
            self.inventory += trade.qty
            self.cash -= trade.qty * trade.price
        else:
            self.inventory -= trade.qty
            self.cash += trade.qty * trade.price
        return mm_side

    # ---- quoting ---------------------------------------------------------------------
    def _sync_quotes(self) -> None:
        """Forget quote ids whose orders are gone (filled/cancelled). Partial fills stay live."""
        for attr_id, attr_px in (("bid_id", "bid_price"), ("ask_id", "ask_price")):
            oid = getattr(self, attr_id)
            if oid is None:
                continue
            o = self.engine.book.get(oid)
            if o is None or o.remaining <= 0:
                setattr(self, attr_id, None)
                setattr(self, attr_px, None)

    def quote_prices(self, mid: int) -> Tuple[int, int]:
        skew = int(self.inventory * self.cfg.inventory_skew)
        bid = mid - self.cfg.base_spread - skew
        ask = mid + self.cfg.base_spread - skew
        if bid >= ask:
            ask = bid + 1

        if self.cfg.post_only:
            best_ask = self.engine.book.best_ask()
            best_bid = self.engine.book.best_bid()
            if best_ask is not None:
                bid = min(bid, best_ask - 1)
            if best_bid is not None:
                ask = max(ask, best_bid + 1)
        return bid, ask

    def _quotes_stale(self, mid: int) -> bool:
        if self.bid_price is None or self.ask_price is None:
            return True
        if abs((mid - self.bid_price) - self.cfg.base_spread) >= self.cfg.refresh_ticks:
            return True
        if abs((self.ask_price - mid) - self.cfg.base_spread) >= self.cfg.refresh_ticks:
            return True
        return False

    def _cancel_quotes(self) -> None:
        for attr_id, attr_px in (("bid_id", "bid_price"), ("ask_id", "ask_price")):
            oid = getattr(self, attr_id)
            if oid is not None:
                self.engine.process(Cancel(oid))
                setattr(self, attr_id, None)
                setattr(self, attr_px, None)

    def step(self, t: int, mid: int) -> List[Trade]:
        """Refresh quotes. Returns any trades our own orders caused (only possible if post_only=False).
        The CALLER must pass them to on_trade() - this method does not account for them."""
        self._sync_quotes()
        disable_bid = self.inventory >= self.cfg.max_inventory
        disable_ask = self.inventory <= -self.cfg.max_inventory
        trades: List[Trade] = []

        if self._quotes_stale(mid):
            self._cancel_quotes()

        bid_price, ask_price = self.quote_prices(mid)

        if not disable_bid and self.bid_id is None:
            oid = f"{MM_PREFIX}bid_{t}"
            trades += self.engine.process(Limit(oid, Side.BUY, bid_price, self.cfg.order_size))
            self.bid_id, self.bid_price = oid, bid_price
        if not disable_ask and self.ask_id is None:
            oid = f"{MM_PREFIX}ask_{t}"
            trades += self.engine.process(Limit(oid, Side.SELL, ask_price, self.cfg.order_size))
            self.ask_id, self.ask_price = oid, ask_price
        return trades

    def flatten(self) -> List[Trade]:
        """Cancel quotes, then liquidate inventory with a market order. Caller must account for trades.
        If the book is too thin, some inventory may remain: that residual is reported, not hidden."""
        self._cancel_quotes()
        if self.inventory == 0:
            return []
        side = Side.SELL if self.inventory > 0 else Side.BUY
        return self.engine.process(Market(f"{MM_PREFIX}flatten", side, abs(self.inventory)))
