from __future__ import annotations

import heapq
from collections import deque
from typing import Deque, Dict, List, Optional, Set, Tuple

from .types import Order, OrderStatus, Side

_DEAD = (OrderStatus.CANCELLED, OrderStatus.FILLED, OrderStatus.REJECTED)


class OrderBook:
    """
    Limit order book with price-time priority.

    Storage
      - bids/asks: price -> FIFO deque of order_ids
      - _bid_heap/_ask_heap: heaps of prices (bids stored negated) for best-price lookup

    Invariant (the thing the original version broke):
      a price is a key in bids/asks  <=>  that price is in the matching heap.
    Both are always created together in add_limit and always removed together in _top,
    so a price level can never exist without being discoverable (or vice versa).

    Cancelled/filled orders are removed lazily from the front of their level when it is next
    inspected, so best_bid()/best_ask() never report a price whose orders are all dead.
    Note this means best_bid()/best_ask() may mutate internal state (cleanup); they are
    logically read-only.
    """

    def __init__(self) -> None:
        self.orders: Dict[str, Order] = {}      # live-or-not-yet-cleaned orders only
        self._seen: Set[str] = set()            # every order_id ever submitted (duplicate guard)
        self.bids: Dict[int, Deque[str]] = {}
        self.asks: Dict[int, Deque[str]] = {}
        self._bid_heap: List[int] = []          # stores -price
        self._ask_heap: List[int] = []          # stores +price

    # ---- id hygiene -------------------------------------------------------------------
    def reserve_id(self, order_id: str) -> None:
        """Every order (limit or market, resting or not) must have a unique id."""
        if order_id in self._seen:
            raise ValueError(f"duplicate order_id: {order_id}")
        self._seen.add(order_id)

    def get(self, order_id: str) -> Optional[Order]:
        return self.orders.get(order_id)

    # ---- best price -------------------------------------------------------------------
    def _side_structs(self, side: Side) -> Tuple[Dict[int, Deque[str]], List[int], int]:
        return (self.bids, self._bid_heap, -1) if side == Side.BUY else (self.asks, self._ask_heap, 1)

    def _top(self, side: Side) -> Optional[int]:
        """Best price on `side` that still has at least one live order, cleaning as we go."""
        levels, heap, sign = self._side_structs(side)
        while heap:
            price = heap[0] * sign
            queue = levels[price]
            while queue:
                order = self.orders.get(queue[0])
                if order is None or order.status in _DEAD or order.remaining <= 0:
                    queue.popleft()
                    if order is not None:
                        del self.orders[order.order_id]
                    continue
                return price
            # level exhausted: remove from BOTH structures so it can be re-created later
            heapq.heappop(heap)
            del levels[price]
        return None

    def best_bid(self) -> Optional[int]:
        return self._top(Side.BUY)

    def best_ask(self) -> Optional[int]:
        return self._top(Side.SELL)

    def book_state(self) -> Tuple[Optional[int], Optional[int]]:
        return self.best_bid(), self.best_ask()

    def best_order(self, side: Side) -> Optional[Order]:
        """First order in the queue at the best price on `side` (time priority)."""
        price = self._top(side)
        if price is None:
            return None
        levels, _, _ = self._side_structs(side)
        return self.orders[levels[price][0]]

    # ---- mutation ---------------------------------------------------------------------
    def add_limit(self, order: Order) -> None:
        if order.price is None:
            raise ValueError("limit order must have price")
        if order.order_id in self.orders:
            raise ValueError("duplicate order_id")
        self.orders[order.order_id] = order

        levels, heap, sign = self._side_structs(order.side)
        if order.price not in levels:
            levels[order.price] = deque()
            heapq.heappush(heap, order.price * sign)
        levels[order.price].append(order.order_id)

    def cancel(self, order_id: str) -> bool:
        """Mark cancelled (lazy removal). True if an open order was cancelled."""
        o = self.orders.get(order_id)
        if o is None or o.status in _DEAD:
            return False
        o.remaining = 0
        o.status = OrderStatus.CANCELLED
        return True

    # ---- read-only views --------------------------------------------------------------
    def depth_at(self, side: Side, price: int) -> int:
        levels, _, _ = self._side_structs(side)
        return sum(self.orders[o].remaining for o in levels.get(price, ()) if o in self.orders)
