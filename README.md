# Behavioral filter on a trend-following strategy

Does adding a behavioral-finance filter improve a plain EMA 20/50 crossover on
daily data, after costs, on data it hasn't seen?

- **Trend signal:** buy when EMA20 crosses above EMA50, sell when it crosses below.
- **Behavioral filter (anchoring / 52-week high):** only take a buy if
  `close / 252-day high >= 0.9`. Exits are unchanged.
- **Tickers:** SPY, QQQ, DIA, NVDA, XOM, INTC.
- **Costs:** 0.1% commission per trade, $10,000 starting cash, all-in / all-out.
- **Periods:** built on 2015-2021 (in-sample), tested once on 2022-2026
  (out-of-sample). Threshold 0.9 and EMA 20/50 were fixed before testing.
- **No look-ahead:** signals use data up to day *t*; trades fill at the open of *t+1*.

## Run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/run_backtest.py
```

Prices are downloaded once from yfinance and cached in `data/` (not committed).
Tables are written to `results/`, figures to `figures/`.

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
4. `fig4_signal_logic.png`: signal logic diagram
