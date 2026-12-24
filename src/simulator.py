from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, List, Optional

from .matching_engine import MatchingEngine
from .strategies.market_maker import MarketMaker, MMConfig, is_mm_order
from .tagged import TaggedTrade
from .types import Limit, Market, Side, Trade


@dataclass
class SimConfig:
    seed: int = 42
    steps: int = 5_000
    start_mid: int = 10_000

    # order flow
    limit_qty: int = 10
    market_qty: int = 5
    prob_market_order: float = 0.30

    # exogenous mid-price process (random walk)
    prob_mid_move: float = 0.20
    mid_move_ticks: int = 1

    # external liquidity placement (limit orders, never cancelled by their owners)
    ext_limit_min_offset: int = 8
    ext_limit_max_offset: int = 20

    # Uninformed momentum-chasing flow. NOTE: with an i.i.d. random-walk mid this carries NO
    # information about future prices, so it is not adverse selection. Kept as a behavioural knob.
    momentum_bias: float = 0.60

    # Informed flow: with this probability a market order is placed by a trader who knows the
    # direction of the mid-price move over the next `informed_horizon` steps. This is the ground
    # truth knob for adverse selection: informed_prob=0 means none exists, by construction.
    informed_prob: float = 0.0
    informed_horizon: int = 20

    # market-maker parameters
    mm_order_size: int = 5
    mm_inventory_skew: float = 0.6
    mm_max_inventory: int = 200
    mm_refresh_ticks: int = 2
    mm_post_only: bool = True

    # volatility-scaled spread
    vol_window: int = 50
    vol_k: float = 3.0
    base_spread_floor: int = 3

    # Short-term mean-reversion shift of the MM's quoting mid. The mid process here is an i.i.d.
    # walk, so there is no mean reversion to exploit: default 0. Only meaningful if you change the
    # price process.
    alpha_strength: int = 0


@dataclass
class SimResult:
    mid: List[int]
    pnl: List[float]
    inv: List[int]
    cash: List[int]
    tagged: List[TaggedTrade]
    steps: int
    end_inventory: int            # after the flatten attempt (non-zero = could not fully liquidate)
    final_pnl: float              # cash + end_inventory * last mid, after liquidation costs
    pre_flatten_pnl: float        # mark-to-market at mid just before flatten (optimistic)
    config: SimConfig = field(repr=False, default=None)


def _tag(t: int, mid: int, tr: Trade, mm_side: Optional[Side]) -> TaggedTrade:
    if mm_side is None:
        side, role = "NONE", ""
    else:
        side = "BID" if mm_side == Side.BUY else "ASK"
        role = "taker" if is_mm_order(tr.taker_order_id) else "maker"
    return TaggedTrade(t, mid, tr.price, tr.qty, tr.maker_order_id, tr.taker_order_id, side, role)


def run_simulation(cfg: SimConfig, engine: Optional[MatchingEngine] = None) -> SimResult:
    rng = random.Random(cfg.seed)          # private RNG: never touches global random state
    eng = engine if engine is not None else MatchingEngine()

    mm = MarketMaker(eng, MMConfig(
        base_spread=cfg.base_spread_floor,
        inventory_skew=cfg.mm_inventory_skew,
        order_size=cfg.mm_order_size,
        max_inventory=cfg.mm_max_inventory,
        refresh_ticks=cfg.mm_refresh_ticks,
        post_only=cfg.mm_post_only,
    ))

    # Pre-draw the whole exogenous mid path so "informed" traders can legitimately know the future.
    moves = [
        rng.choice([-cfg.mid_move_ticks, cfg.mid_move_ticks]) if rng.random() < cfg.prob_mid_move else 0
        for _ in range(cfg.steps)
    ]
    path: List[int] = []
    m = cfg.start_mid
    for mv in moves:
        m += mv
        path.append(m)

    mid_series: List[int] = []
    pnl_series: List[float] = []
    inv_series: List[int] = []
    cash_series: List[int] = []
    tagged: List[TaggedTrade] = []
    recent: Deque[int] = deque(maxlen=cfg.vol_window)

    def account(t: int, mid: int, trades: List[Trade]) -> None:
        for tr in trades:
            tagged.append(_tag(t, mid, tr, mm.on_trade(tr)))

    for t in range(cfg.steps):
        mid = path[t]
        mid_change = moves[t]

        recent.append(mid_change)
        vol = sum(abs(x) for x in recent) / len(recent) if len(recent) > 1 else 0.0
        mm.cfg.base_spread = max(cfg.base_spread_floor, cfg.base_spread_floor + int(cfg.vol_k * vol))

        alpha_bias = 0
        if cfg.alpha_strength and len(recent) >= 3:
            last3 = list(recent)[-3:]
            if all(x > 0 for x in last3):
                alpha_bias = -cfg.alpha_strength
            elif all(x < 0 for x in last3):
                alpha_bias = cfg.alpha_strength

        account(t, mid, mm.step(t, mid + alpha_bias))

        oid = f"ext_{t}"
        if rng.random() < cfg.prob_market_order:
            future = path[min(t + cfg.informed_horizon, cfg.steps - 1)] - mid
            if cfg.informed_prob > 0 and future != 0 and rng.random() < cfg.informed_prob:
                side = Side.BUY if future > 0 else Side.SELL          # informed: knows where mid goes
            elif mid_change > 0:
                side = Side.BUY if rng.random() < cfg.momentum_bias else Side.SELL
            elif mid_change < 0:
                side = Side.SELL if rng.random() < cfg.momentum_bias else Side.BUY
            else:
                side = rng.choice([Side.BUY, Side.SELL])
            trades = eng.process(Market(oid, side, cfg.market_qty))
        else:
            side = rng.choice([Side.BUY, Side.SELL])
            offset = rng.randint(cfg.ext_limit_min_offset, cfg.ext_limit_max_offset)
            price = mid - offset if side == Side.BUY else mid + offset
            trades = eng.process(Limit(oid, side, price, cfg.limit_qty))
        account(t, mid, trades)

        mid_series.append(mid)
        inv_series.append(mm.inventory)
        cash_series.append(mm.cash)
        pnl_series.append(mm.mark_to_market(mid))

    last_mid = mid_series[-1]
    pre_flatten = mm.mark_to_market(last_mid)
    account(cfg.steps - 1, last_mid, mm.flatten())           # liquidation trades ARE accounted for

    return SimResult(
        mid=mid_series, pnl=pnl_series, inv=inv_series, cash=cash_series, tagged=tagged,
        steps=cfg.steps, end_inventory=mm.inventory, final_pnl=mm.mark_to_market(last_mid),
        pre_flatten_pnl=pre_flatten, config=cfg,
    )
