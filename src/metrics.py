from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

from .simulator import SimResult
from .tagged import TaggedTrade


def compute_drawdown(series: Sequence[float]) -> float:
    """Most negative peak-to-trough change in the series (in PnL units, <= 0)."""
    peak = -float("inf")
    max_dd = 0.0
    for x in series:
        peak = max(peak, x)
        max_dd = min(max_dd, x - peak)
    return float(max_dd)


def sharpe_per_step(pnl: Sequence[float]) -> float:
    """Mean/std of per-step PnL changes. NOT annualised: a simulation step has no calendar meaning,
    so any annualisation factor (the old sqrt(252)) would be invented."""
    r = np.diff(np.asarray(pnl, dtype=float))
    if len(r) < 2:
        return 0.0
    sd = float(np.std(r, ddof=1))
    return 0.0 if sd == 0.0 else float(np.mean(r) / sd)


def mm_execution_metrics(
    tagged: List[TaggedTrade], mid: Sequence[int], horizon_steps: int = 20
) -> Dict[str, float]:
    """
    Per-unit market-maker execution quality, all in ticks, positive = good for the market maker,
    except adverse_selection where positive = the price moved against the maker.

      spread_capture   = distance from the mid at fill time to the fill price (in the maker's favour)
      realized_spread  = the same, measured against the mid `horizon_steps` later (a 'markout')
      adverse_selection = spread_capture - realized_spread
                        = how far the mid moved against the maker after the fill

    Fills closer than `horizon_steps` to the end of the run have no future mid, so they are EXCLUDED
    from realized_spread/adverse_selection (the previous version silently substituted the fill-time
    mid, which forced the two numbers to agree).
    Averages are weighted by filled quantity.
    """
    n = len(mid)
    cap_w = cap_q = 0.0
    real_w = adv_w = real_q = 0.0
    fills = markout_fills = 0
    bid_fills = ask_fills = 0

    for tr in tagged:
        if tr.mm_side == "NONE":
            continue
        fills += 1
        sign = 1 if tr.mm_side == "BID" else -1          # BID: maker bought, profits if mid rises
        bid_fills += tr.mm_side == "BID"
        ask_fills += tr.mm_side == "ASK"
        capture = sign * (tr.mid - tr.price)
        cap_w += capture * tr.qty
        cap_q += tr.qty
        j = tr.step + horizon_steps
        if j < n:
            realized = sign * (mid[j] - tr.price)
            real_w += realized * tr.qty
            adv_w += (capture - realized) * tr.qty
            real_q += tr.qty
            markout_fills += 1

    return {
        "mm_fills": float(fills),
        "bid_fills": float(bid_fills),
        "ask_fills": float(ask_fills),
        "markout_fills": float(markout_fills),
        "avg_spread_capture_ticks": cap_w / cap_q if cap_q else 0.0,
        "avg_realized_spread_ticks": real_w / real_q if real_q else 0.0,
        "avg_adverse_selection_ticks": adv_w / real_q if real_q else 0.0,
    }


def summary_stats(res: SimResult) -> Dict[str, float]:
    stats = {
        "trades": float(len(res.tagged)),
        "final_pnl": float(res.final_pnl),
        "pre_flatten_pnl": float(res.pre_flatten_pnl),
        "max_drawdown": compute_drawdown(res.pnl),
        "sharpe_per_step": sharpe_per_step(res.pnl),
        "max_inventory": float(max(res.inv)),
        "min_inventory": float(min(res.inv)),
        "end_inventory": float(res.end_inventory),
        "mid_start": float(res.mid[0]),
        "mid_end": float(res.mid[-1]),
    }
    stats.update(mm_execution_metrics(res.tagged, res.mid))
    return stats
