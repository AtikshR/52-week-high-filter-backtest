# Behavioral filter on a trend-following strategy

Does adding a behavioral-finance filter improve a plain EMA 20/50 crossover on
daily data, after costs, on data it hasn't seen?

## Main finding

**No.** Taking EMA buys only near the 52-week high lowered the Sharpe ratio on
5 of 6 tickers in-sample (2015-2021). Out-of-sample (2022-2026) it helped on 3
and hurt on 3, with no consistent direction. Trend signals often fire soon after a
sell-off, while the price is still below its old high, so the filter can
block profitable re-entries after a sell-off and leave the strategy in cash.

![Filter edge in-sample vs out-of-sample](figures/fig3_edge_in_vs_out.png)

Separately, the plain EMA strategy earned less than buy & hold on all six
tickers over 2015-2026, with smaller drawdowns on five, but never a higher
Sharpe ratio.

## Setup

- **Trend signal:** buy when EMA20 crosses above EMA50, sell when it crosses below.
- **Behavioral filter (anchoring / 52-week high):** only take a buy if
  `close / 252-day high >= 0.9`. Exits are unchanged.
- **Tickers:** SPY, QQQ, DIA, NVDA, XOM, INTC.
- **Costs:** 0.1% commission per trade, $10,000 starting cash, all-in / all-out.
- **Periods:** built on 2015-2021 (in-sample), tested on 2022-2026
  (out-of-sample) without changing the rules. EMAs and the 52-week high are computed on the full history
  from 2014, then cut to each window, so they are warmed up on day one. Threshold 0.9 and EMA 20/50 were fixed before testing.
- **No look-ahead:** signals use data up to day *t*; trades fill at the open of *t+1*.

## Run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/run_backtest.py
```

Prices are downloaded once from yfinance and cached in `data/` (not committed).
Tables are written to `results/` (in-sample, out-of-sample, full 2015-2026 period and robustness), figures to `figures/`.

## Files

| File | What it does |
|---|---|
| `src/data.py` | Download, clean and cache adjusted daily prices |
| `src/signals.py` | Pure signal functions (EMA, EMA cross, 52-week-high filter) |
| `src/strategy.py` | backtesting.py strategies: buy & hold, EMA cross, EMA cross + filter |
| `src/run_backtest.py` | Runs every comparison, prints tables, saves figures |

## Figures

1. `fig1_equity_curves.png`: buy & hold vs EMA vs EMA + filter
2. `fig2_comparison_table.png`: with vs without the filter, both periods
3. `fig3_edge_in_vs_out.png`: the filter's edge in-sample vs out-of-sample

The written report is `report/report.pdf`.
