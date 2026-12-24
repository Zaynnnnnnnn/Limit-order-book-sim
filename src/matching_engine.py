from __future__ import annotations

from typing import List, Union

from .order_book import OrderBook
from .types import Cancel, Limit, Market, Order, OrderStatus, OrderType, Side, Trade

Event = Union[Limit, Market, Cancel]


class MatchingEngine:
    def __init__(self) -> None:
        self.book = OrderBook()

    def process(self, event: Event) -> List[Trade]:
        if isinstance(event, Cancel):
            self.book.cancel(event.order_id)
            return []

        if isinstance(event, (Limit, Market)):
            self.book.reserve_id(event.order_id)    # raises ValueError on any duplicate id
            is_limit = isinstance(event, Limit)
            order = Order(
                order_id=event.order_id,
                side=event.side,
                qty=event.qty,
                order_type=OrderType.LIMIT if is_limit else OrderType.MARKET,
                price=event.price if is_limit else None,
            )
            return self._execute(order)

        raise TypeError("unknown event type")

    def _execute(self, taker: Order) -> List[Trade]:
        trades: List[Trade] = []
        opposite = taker.side.opp

        while taker.remaining > 0:
            maker = self.book.best_order(opposite)
            if maker is None:
                break

            if taker.order_type == OrderType.LIMIT:
                assert taker.price is not None and maker.price is not None
                if taker.side == Side.BUY and maker.price > taker.price:
                    break
                if taker.side == Side.SELL and maker.price < taker.price:
                    break

            exec_qty = min(taker.remaining, maker.remaining)
            taker.remaining -= exec_qty
            maker.remaining -= exec_qty
            trades.append(Trade(
                price=maker.price,                 # trades execute at the resting order's price
                qty=exec_qty,
                taker_order_id=taker.order_id,
                maker_order_id=maker.order_id,
                taker_side=taker.side,
            ))

            maker.status = OrderStatus.FILLED if maker.remaining == 0 else OrderStatus.PARTIALLY_FILLED
            taker.status = OrderStatus.FILLED if taker.remaining == 0 else OrderStatus.PARTIALLY_FILLED

        if taker.order_type == OrderType.LIMIT and taker.remaining > 0:
            self.book.add_limit(taker)
        return trades
