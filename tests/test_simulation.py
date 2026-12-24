import numpy as np
import pytest

from src.matching_engine import MatchingEngine
from src.metrics import compute_drawdown, mm_execution_metrics, sharpe_per_step
from src.simulator import SimConfig, run_simulation
from src.strategies.market_maker import is_mm_order
from src.tagged import TaggedTrade
from src.types import Side


class LoggingEngine(MatchingEngine):
    """Records every trade the engine produces, from any source, for an independent ledger."""
    def __init__(self):
        super().__init__()
        self.log = []

    def process(self, event):
        trades = super().process(event)
        self.log.extend(trades)
        return trades


def ledger(log):
    """Independent MM position from the raw engine trade log (no MarketMaker code involved)."""
    inv = cash = 0
    for t in log:
        mine_maker, mine_taker = is_mm_order(t.maker_order_id), is_mm_order(t.taker_order_id)
        if mine_maker == mine_taker:
            continue
        bought = (t.taker_side == Side.BUY) if mine_taker else (t.taker_side == Side.SELL)
        inv += t.qty if bought else -t.qty
        cash += -t.qty * t.price if bought else t.qty * t.price
    return inv, cash


@pytest.mark.parametrize("post_only", [True, False])
@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_mm_accounting_matches_raw_trade_log(seed, post_only):
    """Old bug: when the MM's own quote crossed stale liquidity, those fills were dropped
    (inventory off by up to ~1,100 units on one seed)."""
    eng = LoggingEngine()
    res = run_simulation(SimConfig(seed=seed, mm_post_only=post_only), engine=eng)
    inv, cash = ledger(eng.log)
    assert res.end_inventory == inv
    assert res.final_pnl == cash + inv * res.mid[-1]


def test_post_only_mm_never_takes_liquidity():
    eng = LoggingEngine()
    run_simulation(SimConfig(seed=4, mm_post_only=True), engine=eng)
    assert not [t for t in eng.log if is_mm_order(t.taker_order_id) and t.taker_order_id != "mm_flatten"]


def test_flatten_is_accounted_and_inventory_reported():
    """Old bug: the flatten trade was discarded, so end inventory stayed non-zero and unpriced."""
    res = run_simulation(SimConfig(seed=1))
    assert res.end_inventory == 0                              # flatten took effect
    assert any(t.taker_order_id == "mm_flatten" for t in res.tagged)


def test_book_has_no_unreachable_orders_after_simulation():
    eng = LoggingEngine()
    run_simulation(SimConfig(seed=3), engine=eng)
    b = eng.book
    for side, levels, heap, sign in ((Side.BUY, b.bids, b._bid_heap, -1), (Side.SELL, b.asks, b._ask_heap, 1)):
        assert sorted(p * sign for p in heap) == sorted(levels), "heap and level dict out of sync"
        for price, q in levels.items():
            for oid in q:
                o = b.orders.get(oid)
                assert o is None or o.price == price
    bb, ba = b.best_bid(), b.best_ask()
    assert bb is None or ba is None or bb < ba


def test_fill_count_is_realistic_not_starved():
    """Old bug: invisible quotes meant ~22 fills in 5,000 steps; a working book gives hundreds."""
    res = run_simulation(SimConfig(seed=1))
    assert sum(1 for t in res.tagged if t.mm_side != "NONE") > 200


def test_deterministic_given_seed_and_independent_of_global_random():
    import random
    random.seed(1); a = run_simulation(SimConfig(seed=7))
    random.seed(999); random.random(); b = run_simulation(SimConfig(seed=7))
    c = run_simulation(SimConfig(seed=8))
    assert a.pnl == b.pnl and a.tagged == b.tagged
    assert a.pnl != c.pnl


def test_informed_flow_causes_measured_adverse_selection():
    """Ground-truth check on the simulator itself: with no informed flow, measured adverse
    selection must be ~0; with lots of it, clearly positive and PnL clearly lower."""
    def run(p):
        rows = [run_simulation(SimConfig(seed=s, informed_prob=p)) for s in range(1, 13)]
        adv = np.mean([mm_execution_metrics(r.tagged, r.mid)["avg_adverse_selection_ticks"] for r in rows])
        pnl = np.mean([r.final_pnl for r in rows])
        return adv, pnl
    adv0, pnl0 = run(0.0)
    adv5, pnl5 = run(0.5)
    assert abs(adv0) < 0.1
    assert adv5 > adv0 + 0.15
    assert pnl5 < pnl0


# ---- metrics, on hand-computed cases ---------------------------------------------------------
def _tt(step, mid, price, side, qty=1):
    return TaggedTrade(step, mid, price, qty, "mm_x", "ext_y", side, "maker")


def test_metric_definitions_hand_computed():
    mid = [100] * 5 + [99] * 30
    # MM BUYS at 98 when mid is 100; 20 steps later mid is 99.
    m = mm_execution_metrics([_tt(2, 100, 98, "BID")], mid, horizon_steps=20)
    assert m["avg_spread_capture_ticks"] == 2          # 100 - 98
    assert m["avg_realized_spread_ticks"] == 1         # 99 - 98
    assert m["avg_adverse_selection_ticks"] == 1       # mid moved 1 tick against the buyer
    # MM SELLS at 102 when mid is 100; mid later 99 -> favourable move
    m = mm_execution_metrics([_tt(2, 100, 102, "ASK")], mid, horizon_steps=20)
    assert (m["avg_spread_capture_ticks"], m["avg_realized_spread_ticks"], m["avg_adverse_selection_ticks"]) == (2, 3, -1)


def test_fills_without_a_future_mid_are_excluded_not_faked():
    m = mm_execution_metrics([_tt(30, 100, 98, "BID")], [100] * 35, horizon_steps=20)
    assert m["markout_fills"] == 0 and m["avg_adverse_selection_ticks"] == 0.0
    assert m["avg_spread_capture_ticks"] == 2          # capture still counted


def test_drawdown_and_sharpe_basics():
    assert compute_drawdown([0, 5, 3, 8, 2]) == -6
    assert sharpe_per_step([1, 1, 1, 1]) == 0.0        # zero variance
