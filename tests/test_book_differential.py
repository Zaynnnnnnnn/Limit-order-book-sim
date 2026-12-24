"""Differential test: the optimised book must behave exactly like an obviously-correct slow one.

The reference keeps every live order in a plain list and, for each aggressive order, scans for
the best (price, arrival-sequence) opposite order. It is O(n) per match and ugly, but trivially
checkable by eye, which is the point of a reference model.
"""
from dataclasses import dataclass
from typing import List, Optional

from hypothesis import given, settings, strategies as st

from src.matching_engine import MatchingEngine
from src.types import Cancel, Limit, Market, Side


@dataclass
class _Ref:
    oid: str
    side: Side
    price: int
    remaining: int
    seq: int


class ReferenceBook:
    def __init__(self) -> None:
        self.live: List[_Ref] = []
        self.seq = 0

    def _best_opposite(self, side: Side, limit: Optional[int]) -> Optional[_Ref]:
        opp = [o for o in self.live if o.side != side and o.remaining > 0]
        if side == Side.BUY:
            opp = [o for o in opp if limit is None or o.price <= limit]
            return min(opp, key=lambda o: (o.price, o.seq), default=None)
        opp = [o for o in opp if limit is None or o.price >= limit]
        return min(opp, key=lambda o: (-o.price, o.seq), default=None)

    def process(self, ev):
        trades = []
        if isinstance(ev, Cancel):
            self.live = [o for o in self.live if o.oid != ev.order_id]
            return trades
        limit = ev.price if isinstance(ev, Limit) else None
        remaining = ev.qty
        while remaining > 0:
            m = self._best_opposite(ev.side, limit)
            if m is None:
                break
            q = min(remaining, m.remaining)
            trades.append((m.price, q, ev.order_id, m.oid))
            remaining -= q
            m.remaining -= q
            self.live = [o for o in self.live if o.remaining > 0]
        if isinstance(ev, Limit) and remaining > 0:
            self.seq += 1
            self.live.append(_Ref(ev.order_id, ev.side, ev.price, remaining, self.seq))
        return trades

    def best(self, side: Side) -> Optional[int]:
        px = [o.price for o in self.live if o.side == side and o.remaining > 0]
        if not px:
            return None
        return max(px) if side == Side.BUY else min(px)


side_st = st.sampled_from([Side.BUY, Side.SELL])
action_st = st.one_of(
    st.tuples(st.just("limit"), side_st, st.integers(95, 105), st.integers(1, 8)),
    st.tuples(st.just("market"), side_st, st.just(0), st.integers(1, 12)),
    st.tuples(st.just("cancel"), side_st, st.just(0), st.integers(0, 60)),  # last = which id to cancel
)


@settings(max_examples=400, deadline=None)
@given(st.lists(action_st, min_size=1, max_size=80))
def test_engine_matches_reference(actions):
    eng, ref = MatchingEngine(), ReferenceBook()
    ids: List[str] = []
    for n, (kind, side, price, qty) in enumerate(actions):
        if kind == "cancel":
            if not ids:
                continue
            ev = Cancel(ids[qty % len(ids)])
        else:
            oid = f"o{n}"
            ids.append(oid)
            ev = Limit(oid, side, price, qty) if kind == "limit" else Market(oid, side, qty)

        got = [(t.price, t.qty, t.taker_order_id, t.maker_order_id) for t in eng.process(ev)]
        want = ref.process(ev)
        assert got == want, f"trade mismatch on {ev}"
        assert eng.book.best_bid() == ref.best(Side.BUY), f"best_bid mismatch after {ev}"
        assert eng.book.best_ask() == ref.best(Side.SELL), f"best_ask mismatch after {ev}"
        bb, ba = eng.book.best_bid(), eng.book.best_ask()
        assert bb is None or ba is None or bb < ba, "book is crossed"
