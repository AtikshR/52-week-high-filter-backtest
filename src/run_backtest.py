from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import matplotlib.dates
import pandas as pd
from backtesting import Backtest

from data import get_prices, TICKERS, HISTORY_START
from signals import ema, near_52wk_high
from strategy import EmaCross, EmaCross52wk, BuyAndHold

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "figures"
RES_DIR = ROOT / "results"

CASH = 10_000
COMMISSION = 0.001
THRESHOLD = 0.9
PERIODS = {
    "In-sample 2015-2021":     ("2015-01-01", "2022-01-01"),
    "Out-of-sample 2022-2026": ("2022-01-01", "2026-12-01"),
}
FULL_PERIOD = ("Full period 2015-2026", ("2015-01-01", "2026-12-01"))
STRATEGIES = {"Buy & Hold": BuyAndHold, "EMA": EmaCross, "EMA + 52wk": EmaCross52wk}


def prepare(ticker, start, end, threshold=THRESHOLD, fast=20, slow=50):
    full = get_prices(ticker, start=HISTORY_START, end=end)
    full["Fast"] = ema(full["Close"], fast)
    full["Slow"] = ema(full["Close"], slow)
    full["Near52"] = near_52wk_high(full, threshold=threshold)
    return full[full.index >= start]


def backtest(df, strategy):
    bt = Backtest(df, strategy, cash=CASH, commission=COMMISSION,
                  finalize_trades=True)
    return bt.run()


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
    rows, curves = [], {}
    for ticker in TICKERS:
        df = prepare(ticker, start, end)
        for name, strategy in STRATEGIES.items():
            stats = backtest(df, strategy)
            rows.append({"Ticker": ticker, "Strategy": name, **summarise(stats)})
            curves[(ticker, name)] = stats["_equity_curve"]["Equity"]
    return pd.DataFrame(rows), curves


def edge(results):
    wide = results.pivot(index="Ticker", columns="Strategy").loc[TICKERS]
    return pd.DataFrame({
        "Return edge (pp)": wide["Return %"]["EMA + 52wk"] - wide["Return %"]["EMA"],
        "Ann. return edge (pp)": wide["Ann. Ret %"]["EMA + 52wk"] - wide["Ann. Ret %"]["EMA"],
        "Sharpe edge":      wide["Sharpe"]["EMA + 52wk"] - wide["Sharpe"]["EMA"],
        "Max DD edge (pp)": wide["Max DD %"]["EMA + 52wk"] - wide["Max DD %"]["EMA"],
    })


def robustness():
    rows = []
    for threshold in (0.85, 0.90, 0.95):
        for fast, slow in ((10, 30), (20, 50), (50, 200)):
            for period, (start, end) in PERIODS.items():
                sharpe_edges, return_edges = [], []
                for ticker in TICKERS:
                    df = prepare(ticker, start, end, threshold=threshold,
                                 fast=fast, slow=slow)
                    plain = backtest(df, EmaCross)
                    filt = backtest(df, EmaCross52wk)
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


FIG_WIDTH = 6.3
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Inter", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 10.5,
    "axes.labelsize": 10.5,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#666666",
    "xtick.color": "#444444",
    "ytick.color": "#444444",
})

COLOURS = {"Buy & Hold": "#9aa0a6", "EMA": "#257de0", "EMA + 52wk": "#f47230"}
LABELS = {"Buy & Hold": "Buy & hold", "EMA": "EMA 20/50",
          "EMA + 52wk": "EMA 20/50 + 52-week-high filter"}
PERIOD_COLOURS = ["#00b894", "#6a4ce2"]


def fig_equity_curves(curves):
    fig, axes = plt.subplots(3, 2, figsize=(FIG_WIDTH, 8.5), sharex=True)
    for ax, ticker in zip(axes.flat, TICKERS):
        for name in STRATEGIES:
            equity = curves[(ticker, name)]
            ax.plot(equity.index, equity / CASH, label=LABELS[name],
                    color=COLOURS[name], linewidth=1.5)
        ax.axvspan(pd.Timestamp("2022-01-01"), equity.index[-1],
                   color="#efefef", zorder=0, linewidth=0)
        ax.set_yscale("log")
        subs = (1,) if ticker == "NVDA" else (1, 2, 5)
        ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(subs=subs))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
        ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.xaxis.set_major_locator(matplotlib.dates.YearLocator(4, month=1, day=1))
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
        ax.tick_params(labelsize=11)
        ax.text(0.04, 0.95, ticker, transform=ax.transAxes, fontsize=13.5,
                fontweight="bold", va="top", ha="left")
        ax.grid(alpha=0.25, linewidth=0.6)
    for ax in axes[:, 0]:
        ax.set_ylabel("Growth of $1", fontsize=11.5)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.0), fontsize=11, handlelength=1.5,
               columnspacing=1.1, handletextpad=0.5)
    fig.tight_layout(rect=(0, 0, 1, 0.965), h_pad=1.6, w_pad=1.2)
    fig.align_ylabels(axes[:, 0])
    fig.savefig(FIG_DIR / "fig1_equity_curves.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_table(results_by_period):
    fig, axes = plt.subplots(len(results_by_period), 1, figsize=(11, 6.2))
    for ax, (period, results) in zip(axes, results_by_period.items()):
        r = results[results["Strategy"] != "Buy & Hold"]
        wide = r.pivot(index="Ticker", columns="Strategy").loc[TICKERS]
        cells, cols = [], []
        for metric, fmt in (("Return %", "{:.0f}"), ("Max DD %", "{:.1f}"),
                            ("Sharpe", "{:.2f}"), ("Trades", "{:.0f}")):
            for strat in ("EMA", "EMA + 52wk"):
                cols.append(f"{metric}\n{strat}")
                cells.append([fmt.format(v) for v in wide[metric][strat]])
        cells = list(map(list, zip(*cells)))
        table = ax.table(cellText=cells, rowLabels=TICKERS, colLabels=cols,
                         loc="center", cellLoc="center")
        table.auto_set_font_size(False)
        table.set_fontsize(12)
        table.scale(1, 1.6)
        for (row, col), cell in table.get_celld().items():
            if row == 0:
                cell.set_height(0.16)
                cell.set_facecolor("#eeeeee")
        ax.axis("off")
        ax.set_title(period, fontsize=12, pad=4)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_comparison_table.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_edge_bars(edges_by_period):
    fig, axes = plt.subplots(1, 2, figsize=(FIG_WIDTH, 2.65), sharey=True)
    y = range(len(TICKERS))
    height = 0.38
    xlabels = {"Sharpe edge": "Change in Sharpe ratio",
               "Ann. return edge (pp)": "Change in annual return (pp)"}
    for ax, metric in zip(axes, ("Sharpe edge", "Ann. return edge (pp)")):
        for i, (period, e) in enumerate(edges_by_period.items()):
            ax.barh([p + (i - 0.5) * height for p in y], e[metric], height * 0.92,
                    label=period.replace(" 2015-2021", " 2015–21")
                                .replace(" 2022-2026", " 2022–26"),
                    color=PERIOD_COLOURS[i])
        ax.axvline(0, color="#333333", linewidth=0.9)
        ax.set_yticks(list(y))
        ax.set_yticklabels(TICKERS)
        ax.tick_params(axis="y", labelsize=10.5, length=0)
        ax.set_xlabel(xlabels[metric])
        ax.grid(axis="x", alpha=0.25, linewidth=0.6)
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(FIG_DIR / "fig3_edge_in_vs_out.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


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

    full_name, (start, end) = FULL_PERIOD
    full_results, full_curves = run_period(start, end)
    full_results.round(2).to_csv(RES_DIR / "full_period_results.csv", index=False)
    print(f"\n=== {full_name} ===")
    print(full_results.set_index(["Ticker", "Strategy"]).round(2).to_string())

    print("\n=== Robustness (mean over 6 tickers; main result = 0.9, 20/50) ===")
    rob = robustness()
    rob.round(3).to_csv(RES_DIR / "robustness.csv", index=False)
    print(rob.round(3).to_string(index=False))

    fig_equity_curves(full_curves)
    fig_table(results_by_period)
    fig_edge_bars(edges_by_period)
    print(f"\nFigures saved to {FIG_DIR}")
