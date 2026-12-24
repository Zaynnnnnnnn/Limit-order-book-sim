from __future__ import annotations

from dataclasses import replace
from typing import Dict, List, Tuple

import numpy as np

from .metrics import summary_stats
from .simulator import SimConfig, run_simulation

_KEYS = ["final_pnl", "max_drawdown", "sharpe_per_step", "mm_fills", "end_inventory",
         "avg_spread_capture_ticks", "avg_realized_spread_ticks", "avg_adverse_selection_ticks"]


def run_one(cfg: SimConfig) -> Dict[str, float]:
    stats = summary_stats(run_simulation(cfg))
    row = {"seed": float(cfg.seed)}
    row.update({k: float(stats[k]) for k in _KEYS})
    return row


def monte_carlo(base_cfg: SimConfig, seeds: List[int]) -> Tuple[List[Dict[str, float]], Dict[str, float]]:
    rows = [run_one(replace(base_cfg, seed=s)) for s in seeds]
    col = lambda name: np.array([r[name] for r in rows], dtype=float)  # noqa: E731
    pnl = col("final_pnl")
    n = len(pnl)
    sd = float(pnl.std(ddof=1)) if n > 1 else 0.0
    se = sd / np.sqrt(n) if n > 1 else 0.0
    mean = float(pnl.mean())
    summary = {
        "n": float(n),
        "pnl_mean": mean,
        "pnl_std": sd,
        "pnl_se": float(se),                                   # standard error of the mean
        "pnl_ci95_lo": mean - 1.96 * se,                       # normal-approx 95% CI for the MEAN
        "pnl_ci95_hi": mean + 1.96 * se,
        "pnl_t": mean / se if se > 0 else 0.0,                 # t-statistic vs. zero mean
        "pnl_p05": float(np.percentile(pnl, 5)),
        "pnl_p50": float(np.percentile(pnl, 50)),
        "pnl_p95": float(np.percentile(pnl, 95)),
        "frac_seeds_positive": float((pnl > 0).mean()),
        "dd_mean": float(col("max_drawdown").mean()),
        "fills_mean": float(col("mm_fills").mean()),
        "end_inv_abs_mean": float(np.abs(col("end_inventory")).mean()),
        "spread_mean": float(col("avg_spread_capture_ticks").mean()),
        "realized_mean": float(col("avg_realized_spread_ticks").mean()),
        "adv_mean": float(col("avg_adverse_selection_ticks").mean()),
    }
    return rows, summary


def grid_search(base_cfg: SimConfig, seeds: List[int], param_grid: List[Dict[str, float]]) -> List[Dict[str, float]]:
    """Evaluate each parameter set on the SAME seeds. Results are returned in grid order, not sorted by
    PnL: sorting by the metric you then report is how selection bias sneaks in."""
    out = []
    for params in param_grid:
        _, s = monte_carlo(replace(base_cfg, **params), seeds)
        out.append({**params, **s})
    return out
