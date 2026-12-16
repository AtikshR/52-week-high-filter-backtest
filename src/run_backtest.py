"""Runs the whole study and writes every table and figure for the report.

Day 1: plain EMA 20/50 vs buy-and-hold.
Day 2: EMA 20/50 with vs without the 52-week-high filter, on 2015-2021 only.
Day 3: the same fixed rules on 2022-2026 (out-of-sample), plus robustness checks.

Usage:  python src/run_backtest.py
Output: tables printed + saved to results/, figures saved to figures/.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                       # save figures to files, no windows
import matplotlib.pyplot as plt
import matplotlib.ticker
import pandas as pd
from backtesting import Backtest

from data import get_prices, TICKERS, HISTORY_START
from signals import near_52wk_high
from strategy import EmaCross, EmaCross52wk, BuyAndHold

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "figures"
RES_DIR = ROOT / "results"

# Fixed before looking at any results. Do not tune these on the test period.
CASH = 10_000
COMMISSION = 0.001
THRESHOLD = 0.9
PERIODS = {
    "In-sample 2015-2021":     ("2015-01-01", "2022-01-01"),
    "Out-of-sample 2022-2026": ("2022-01-01", "2026-12-01"),
}
STRATEGIES = {"Buy & Hold": BuyAndHold, "EMA": EmaCross, "EMA + 52wk": EmaCross52wk}


# ---------------------------------------------------------------- running

def prepare(ticker, start, end, threshold=THRESHOLD):
    """Prices for [start, end) with a Near52 column.

    The 52-week high is computed on the full history from 2014 and only then
    cut to the test window, so the filter is already 'warm' on day one.
    """
    full = get_prices(ticker, start=HISTORY_START, end=end)
    full["Near52"] = near_52wk_high(full, threshold=threshold)
    return full[full.index >= start]


def backtest(df, strategy, **params):
    bt = Backtest(df, strategy, cash=CASH, commission=COMMISSION,
                  finalize_trades=True)
    return bt.run(**params)


def summarise(stats):
    return {
        "Return %":   stats["Return [%]"],
        "Ann. Ret %": stats["Return (Ann.) [%]"],
        "Max DD %":   stats["Max. Drawdown [%]"],
        "Sharpe":     stats["Sharpe Ratio"],
        "Trades":     stats["# Trades"],
        "Exposure %": stats["Exposure Time [%]"],
    }


def run_period(start, end):
    """One row per (ticker, strategy). Also returns the equity curves."""
    rows, curves = [], {}
    for ticker in TICKERS:
        df = prepare(ticker, start, end)
        for name, strategy in STRATEGIES.items():
            stats = backtest(df, strategy)
            rows.append({"Ticker": ticker, "Strategy": name, **summarise(stats)})
            curves[(ticker, name)] = stats["_equity_curve"]["Equity"]
    return pd.DataFrame(rows), curves


def edge(results):
    """Filter's edge per ticker: (EMA + 52wk) minus plain EMA."""
    wide = results.pivot(index="Ticker", columns="Strategy").loc[TICKERS]
    return pd.DataFrame({
        "Return edge (pp)": wide["Return %"]["EMA + 52wk"] - wide["Return %"]["EMA"],
        "Ann. return edge (pp)": wide["Ann. Ret %"]["EMA + 52wk"] - wide["Ann. Ret %"]["EMA"],
        "Sharpe edge":      wide["Sharpe"]["EMA + 52wk"] - wide["Sharpe"]["EMA"],
        "Max DD edge (pp)": wide["Max DD %"]["EMA + 52wk"] - wide["Max DD %"]["EMA"],
    })


def robustness():
    """Average filter edge across tickers when the fixed choices are changed.

    This is NOT a search for better parameters: the main result stays at
    threshold 0.9 and EMA 20/50. It only asks whether the conclusion flips
    when those choices move a little.
    """
    rows = []
    for threshold in (0.85, 0.90, 0.95):
        for fast, slow in ((10, 30), (20, 50), (50, 200)):
            for period, (start, end) in PERIODS.items():
                sharpe_edges, return_edges = [], []
                for ticker in TICKERS:
                    df = prepare(ticker, start, end, threshold=threshold)
                    plain = backtest(df, EmaCross, fast=fast, slow=slow)
                    filt = backtest(df, EmaCross52wk, fast=fast, slow=slow)
                    sharpe_edges.append(filt["Sharpe Ratio"] - plain["Sharpe Ratio"])
                    return_edges.append(filt["Return [%]"] - plain["Return [%]"])
                rows.append({
                    "Threshold": threshold, "EMA": f"{fast}/{slow}", "Period": period,
                    "Mean Sharpe edge": pd.Series(sharpe_edges).mean(),
                    "Tickers where filter helps (Sharpe)":
                        f"{sum(e > 0 for e in sharpe_edges)}/{len(TICKERS)}",
                    "Mean return edge (pp)": pd.Series(return_edges).mean(),
                })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures

COLOURS = {"Buy & Hold": "#9aa0a6", "EMA": "#1f77b4", "EMA + 52wk": "#d62728"}


def fig_equity_curves():
    """Figure 1: equity curves over the full 2015-2026 run, test period shaded."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
    for ax, ticker in zip(axes.flat, TICKERS):
        df = prepare(ticker, "2015-01-01", "2026-12-01")
        for name, strategy in STRATEGIES.items():
            equity = backtest(df, strategy)["_equity_curve"]["Equity"]
            ax.plot(equity.index, equity / CASH, label=name,
                    color=COLOURS[name], linewidth=1.2)
        ax.axvspan(pd.Timestamp("2022-01-01"), equity.index[-1],
                   color="#f2f2f2", zorder=0)
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_title(ticker)
        ax.grid(alpha=0.3)
    axes[0, 0].set_ylabel("Growth of $1 (log scale)")
    axes[1, 0].set_ylabel("Growth of $1 (log scale)")
    axes[0, 0].legend(loc="upper left", fontsize=9)
    fig.suptitle("Figure 1. Buy & hold vs EMA 20/50 vs EMA + 52-week-high filter "
                 "(one continuous run; grey = out-of-sample 2022-2026), 0.1% costs")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_equity_curves.png", dpi=150)
    plt.close(fig)


def fig_table(results_by_period):
    """Figure 2: comparison table, with vs without the filter, both periods."""
    fig, axes = plt.subplots(len(results_by_period), 1, figsize=(13, 7.5))
    for ax, (period, results) in zip(axes, results_by_period.items()):
        r = results[results["Strategy"] != "Buy & Hold"]
        wide = r.pivot(index="Ticker", columns="Strategy").loc[TICKERS]
        cells, cols = [], []
        for metric, fmt in (("Return %", "{:.0f}"), ("Max DD %", "{:.1f}"),
                            ("Sharpe", "{:.2f}"), ("Trades", "{:.0f}")):
            for strat in ("EMA", "EMA + 52wk"):
                cols.append(f"{metric}\n{strat}")
                cells.append([fmt.format(v) for v in wide[metric][strat]])
        cells = list(map(list, zip(*cells)))          # columns -> rows
        table = ax.table(cellText=cells, rowLabels=TICKERS, colLabels=cols,
                         loc="center", cellLoc="center")
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 1.6)
        for (row, col), cell in table.get_celld().items():
            if row == 0:
                cell.set_height(0.16)
                cell.set_facecolor("#eeeeee")
        ax.axis("off")
        ax.set_title(period, fontsize=11, pad=4)
    fig.suptitle("Figure 2. EMA 20/50 with vs without the 52-week-high filter (0.1% costs)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_comparison_table.png", dpi=150)
    plt.close(fig)


def fig_edge_bars(edges_by_period):
    """Figure 3: filter's edge, in-sample vs out-of-sample, per ticker."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    x = range(len(TICKERS))
    width = 0.38
    colours = ["#1f77b4", "#ff7f0e"]
    for ax, metric in zip(axes, ("Sharpe edge", "Ann. return edge (pp)")):
        for i, (period, e) in enumerate(edges_by_period.items()):
            ax.bar([p + (i - 0.5) * width for p in x], e[metric], width,
                   label=period, color=colours[i])
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xticks(list(x))
        ax.set_xticklabels(TICKERS)
        ax.set_title(f"{metric}: EMA + 52wk minus plain EMA")
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend()
    fig.suptitle("Figure 3. Does the filter's edge survive out of sample? "
                 "(above 0 = filter helped)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_edge_in_vs_out.png", dpi=150)
    plt.close(fig)


def fig_signal_logic():
    """Figure 4: diagram of the signal logic."""
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 4.2)
    ax.axis("off")

    def box(x, y, text, colour):
        ax.text(x, y, text, ha="center", va="center", fontsize=10,
                bbox=dict(boxstyle="round,pad=0.5", fc=colour, ec="#444444"))

    def arrow(x1, y1, x2, y2, label=""):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", color="#444444"))
        if label:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.15, label, ha="center",
                    fontsize=9, color="#444444")

    box(1.2, 3.0, "Daily close\n(day t)", "#eeeeee")
    box(4.0, 3.0, "Trend signal:\nEMA20 crosses\nabove EMA50?", "#d6e6f5")
    box(7.3, 3.0, "Behavioral condition:\nclose / 52-week high\n≥ 0.9?", "#f8d9d9")
    box(10.0, 3.0, "BUY at\nnext open\n(day t+1)", "#d9f0d9")
    box(7.3, 0.9, "Skip this cross\n(stay in cash)", "#eeeeee")
    box(2.6, 0.9, "Exit rule (unchanged, checked every day):\n"
                  "EMA20 crosses below EMA50 → SELL at next open", "#d6e6f5")

    arrow(1.95, 3.0, 2.95, 3.0)
    arrow(5.05, 3.0, 5.95, 3.0, "yes")
    arrow(8.65, 3.0, 9.3, 3.0, "yes")
    arrow(7.3, 2.35, 7.3, 1.45)
    ax.text(7.45, 1.9, "no", fontsize=9, color="#444444")
    ax.set_title("Figure 4. Signal logic: trend signal × behavioral (anchoring) condition")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_signal_logic.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- main

if __name__ == "__main__":
    FIG_DIR.mkdir(exist_ok=True)
    RES_DIR.mkdir(exist_ok=True)
    pd.set_option("display.width", 200)

    results_by_period, edges_by_period = {}, {}
    for period, (start, end) in PERIODS.items():
        results, _ = run_period(start, end)
        results_by_period[period] = results
        edges_by_period[period] = edge(results)

        slug = "in_sample" if period.startswith("In") else "out_of_sample"
        results.round(2).to_csv(RES_DIR / f"{slug}_results.csv", index=False)
        edges_by_period[period].round(3).to_csv(RES_DIR / f"{slug}_edge.csv")

        print(f"\n=== {period} ===")
        print(results.set_index(["Ticker", "Strategy"]).round(2).to_string())
        print(f"\nFilter edge ({period}):")
        print(edges_by_period[period].round(3).to_string())

    print("\n=== Robustness (mean over 6 tickers; main result = 0.9, 20/50) ===")
    rob = robustness()
    rob.round(3).to_csv(RES_DIR / "robustness.csv", index=False)
    print(rob.round(3).to_string(index=False))

    fig_equity_curves()
    fig_table(results_by_period)
    fig_edge_bars(edges_by_period)
    fig_signal_logic()
    print(f"\nFigures saved to {FIG_DIR}")
