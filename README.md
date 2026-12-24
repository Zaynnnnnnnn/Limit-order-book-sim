# Limit order book simulator

A limit order book with price-time priority, a simple market maker, and a simulated stream of orders for it to trade against. Runs are seeded, so the same config and seed always give the same result.

This is a learning and research project. It is not a trading system and it doesn't model any real exchange.

## Running it

```bash
pip install -r requirements.txt
python -m pytest -q
python -m src.cli --mc --n 50      # Monte Carlo over 50 seeds
python -m src.cli --grid --n 50    # sweep the share of informed flow
```

## Layout

- `src/order_book.py` and `src/matching_engine.py`: the book and the matching logic. Prices are integer ticks, trades happen at the resting order's price, and every order id must be unique.
- `src/strategies/market_maker.py`: quotes one bid and one ask around the mid, widens when recent volatility is high, and shifts its quotes against its inventory. Quotes are post-only by default.
- `src/simulator.py`: the mid price is a random walk. Other traders send market orders and limit orders. A configurable share of the market orders come from traders who know which way the mid will move over the next 20 steps (informed flow).
- `src/metrics.py` and `src/experiments.py`: spread capture, realised spread, adverse selection, and Monte Carlo runs with standard errors.

## Tests

- The book is compared against a slow, simple reference book on random sequences of orders and cancels (Hypothesis). Trades and best bid/ask have to match exactly.
- The market maker's inventory and cash are checked against a ledger built from the raw trade log.
- With no informed flow, measured adverse selection should be close to zero. With a lot of it, it should be clearly positive and PnL lower. This tests the simulator itself.
- Each bug in the last section has a test that failed before the fix.

## Example output

50 seeds, 5,000 steps, default settings:

| informed_prob | mean PnL (95% CI) | fills | spread capture | realised spread | adverse selection |
|---|---|---|---|---|---|
| 0.00 | 3905 (3655-4155) | 555 | 1.43 | 1.60 | 0.01 |
| 0.10 | 3809 (3563-4055) | 558 | 1.43 | 1.54 | 0.06 |
| 0.25 | 3508 (3286-3731) | 550 | 1.43 | 1.46 | 0.15 |
| 0.50 | 2913 (2739-3087) | 516 | 1.46 | 1.33 | 0.31 |

The market maker makes money here because the simulation gives it plenty of uninformed flow to trade against. That comes from the assumptions, not from any real market. What matters in the table is the trend: more informed flow means lower PnL and higher measured adverse selection.

## Limitations

- The mid price is a random walk that nobody's orders move, so there is no price discovery.
- External limit orders are never cancelled, so stale liquidity builds up away from the mid.
- No queue position beyond FIFO, no latency, no fees, no self-trade prevention for other traders.
- Informed traders know the future exactly over a fixed horizon. Real information is much noisier.
- At the end of a run the market maker sells or buys back its inventory with a market order. If the book is too thin, some inventory can be left over, and that is reported as `end_inventory`.
- Matching is plain Python. Fine for thousands of steps, too slow for production volumes.

## Bugs fixed from the first version

1. When a market order used up a whole price level, the level was dropped from the heap but kept in the dict. Later orders at that price could never be matched. This affected roughly 40% of resting orders in a run. Levels holding only cancelled orders were also reported as the best price.
2. The market maker ignored trades caused by its own quotes crossing the book, and ignored its final liquidation trade, so inventory and PnL were wrong.
3. "Adverse selection" fell back to the spread capture figure for 69% of fills, so the two numbers looked almost the same. It is now measured properly, and fills with no later mid price are left out.
4. The first version's headline result (mean PnL 447) came from bug 1. It showed about 22 fills per run instead of about 555.
