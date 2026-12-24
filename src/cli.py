from __future__ import annotations

import argparse

from .experiments import grid_search, monte_carlo
from .metrics import summary_stats
from .simulator import SimConfig, run_simulation


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mc", action="store_true", help="Run Monte Carlo across many seeds")
    p.add_argument("--grid", action="store_true", help="Sweep informed-flow probability (uses Monte Carlo)")
    p.add_argument("--n", type=int, default=50, help="Number of seeds for Monte Carlo")
    p.add_argument("--informed-prob", type=float, default=0.0, help="Probability a market order is informed")
    args = p.parse_args()

    base = SimConfig(informed_prob=args.informed_prob)
    seeds = list(range(1, args.n + 1))

    if args.grid:
        print(f"\nInformed-flow sweep ({args.n} seeds each, grid order)")
        for r in grid_search(base, seeds, [{"informed_prob": x} for x in (0.0, 0.1, 0.25, 0.5)]):
            print(f"informed_prob={r['informed_prob']:.2f} | pnl_mean={r['pnl_mean']:.0f} "
                  f"(95% CI {r['pnl_ci95_lo']:.0f}..{r['pnl_ci95_hi']:.0f}) | fills={r['fills_mean']:.0f} | "
                  f"capture={r['spread_mean']:.2f} realized={r['realized_mean']:.2f} adverse={r['adv_mean']:.2f}")
        return

    if args.mc:
        rows, s = monte_carlo(base, seeds)
        print("\nMonte Carlo Summary")
        print(f"Seeds: {int(s['n'])}")
        print(f"PnL mean: {s['pnl_mean']:.1f}  (SE {s['pnl_se']:.1f}, 95% CI {s['pnl_ci95_lo']:.1f}..{s['pnl_ci95_hi']:.1f}, t={s['pnl_t']:.2f})")
        print(f"PnL std / p05 / p50 / p95: {s['pnl_std']:.1f} / {s['pnl_p05']:.1f} / {s['pnl_p50']:.1f} / {s['pnl_p95']:.1f}")
        print(f"Seeds with positive PnL: {s['frac_seeds_positive']:.0%}")
        print(f"Avg fills: {s['fills_mean']:.1f} | mean |end inventory|: {s['end_inv_abs_mean']:.1f}")
        print(f"Spread capture {s['spread_mean']:.2f} | realized spread {s['realized_mean']:.2f} | adverse selection {s['adv_mean']:.2f} (ticks)")
        print(f"Avg max drawdown: {s['dd_mean']:.1f}")
        return

    res = run_simulation(base)
    st = summary_stats(res)
    print("\nSimulation complete")
    print(f"Trades: {int(st['trades'])} | MM fills: {int(st['mm_fills'])} (bid={int(st['bid_fills'])}, ask={int(st['ask_fills'])})")
    print(f"Final PnL (after liquidation): {st['final_pnl']:.1f} | before flatten: {st['pre_flatten_pnl']:.1f}")
    print(f"Max drawdown: {st['max_drawdown']:.1f} | Sharpe (per step): {st['sharpe_per_step']:.3f}")
    print(f"Inventory min/max/end: {int(st['min_inventory'])}/{int(st['max_inventory'])}/{int(st['end_inventory'])}")
    print(f"Spread capture {st['avg_spread_capture_ticks']:.2f} | realized {st['avg_realized_spread_ticks']:.2f} | adverse {st['avg_adverse_selection_ticks']:.2f} ticks")


if __name__ == "__main__":
    main()
