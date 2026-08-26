"""Visualization utilities for the lender-side allocation experiments.

All plots use matplotlib. Figures are saved to the specified paths.
"""

import logging
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

FIGSIZE_WIDE = (12, 5)
FIGSIZE_SQUARE = (8, 6)
FIGSIZE_TALL = (10, 8)


def _save_or_show(fig: plt.Figure, save_path: str | None) -> None:
    """Save figure to file or display it."""
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved plot to {save_path}")
    plt.close(fig)


def plot_allocation_paths(
    results_df: pd.DataFrame,
    market_names: list[str],
    title: str,
    save_path: str | None = None,
) -> None:
    """Plot daily allocation paths for each market over time.

    Args:
        results_df: Backtest results DataFrame with alloc_{market_name} columns.
        market_names: List of market names to plot.
        title: Plot title.
        save_path: If provided, save figure to this path.
    """
    fig, ax = plt.subplots(figsize=FIGSIZE_WIDE)
    dates = pd.to_datetime(results_df["date"])
    budget = results_df["budget"].iloc[0] if "budget" in results_df.columns else 1.0

    for name in market_names:
        col = f"alloc_{name}"
        if col in results_df.columns:
            vals = results_df[col].values / budget * 100  # as % of budget
            ax.plot(dates, vals, label=name, linewidth=1.5)

    if "x0" in results_df.columns:
        vals = results_df["x0"].values / budget * 100
        ax.plot(dates, vals, label="External (x0)", linestyle="--", linewidth=1.5, color="gray")

    ax.set_title(title, fontsize=13)
    ax.set_xlabel("Date")
    ax.set_ylabel("Allocation (% of budget)")
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(decimals=0))
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate()
    _save_or_show(fig, save_path)


def plot_reserve_series(
    panel_df: pd.DataFrame,
    market_ids: list[str],
    market_names: list[str],
    title: str,
    save_path: str | None = None,
    col: str = "supply_assets",
) -> None:
    """Plot supply or borrow reserve time series for selected markets.

    Args:
        panel_df: Panel DataFrame with 'date', 'market_id', and col columns.
        market_ids: Market IDs to plot.
        market_names: Corresponding human-readable names.
        title: Plot title.
        save_path: Output file path.
        col: Column to plot (default 'supply_assets').
    """
    fig, ax = plt.subplots(figsize=FIGSIZE_WIDE)
    for mid, name in zip(market_ids, market_names):
        mkt_df = panel_df[panel_df["market_id"] == mid].sort_values("date")
        if not mkt_df.empty and col in mkt_df.columns:
            ax.plot(pd.to_datetime(mkt_df["date"]), mkt_df[col] / 1e6, label=name, linewidth=1.5)

    ax.set_title(title, fontsize=13)
    ax.set_xlabel("Date")
    ax.set_ylabel(f"{col} (millions)")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate()
    _save_or_show(fig, save_path)


def plot_apy_comparison(
    strategies_dict: dict[str, pd.DataFrame],
    title: str,
    save_path: str | None = None,
) -> None:
    """Plot cumulative return paths for multiple strategies.

    Args:
        strategies_dict: Dict of {strategy_name: DataFrame with date, annualized_apy columns}.
        title: Plot title.
        save_path: Output file path.
    """
    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE_WIDE)

    colors = plt.cm.tab10.colors

    # Left: APY bar chart
    ax_bar = axes[0]
    names = list(strategies_dict.keys())
    apys = []
    for name, df in strategies_dict.items():
        if df.empty or "annualized_apy" not in df.columns:
            apys.append(0.0)
        else:
            apys.append(float(df["annualized_apy"].iloc[-1]) * 100)

    bars = ax_bar.bar(names, apys, color=colors[:len(names)])
    ax_bar.set_title("Annualized APY by Strategy")
    ax_bar.set_ylabel("APY (%)")
    ax_bar.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
    for bar, val in zip(bars, apys):
        ax_bar.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.05,
            f"{val:.2f}%",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax_bar.grid(True, axis="y", alpha=0.3)

    # Right: cumulative return over time
    ax_cum = axes[1]
    for i, (name, df) in enumerate(strategies_dict.items()):
        if df.empty or "cumulative_return" not in df.columns:
            continue
        dates = pd.to_datetime(df["date"])
        ax_cum.plot(dates, df["cumulative_return"] * 100, label=name, color=colors[i], linewidth=1.5)

    ax_cum.set_title("Cumulative Return Over Time")
    ax_cum.set_xlabel("Date")
    ax_cum.set_ylabel("Cumulative Return (%)")
    ax_cum.legend(loc="best", fontsize=8)
    ax_cum.grid(True, alpha=0.3)
    ax_cum.figure.autofmt_xdate()

    fig.suptitle(title, fontsize=13)
    plt.tight_layout()
    _save_or_show(fig, save_path)


def plot_objective_vs_budget(
    budgets: list[float],
    apys: list[float],
    title: str,
    save_path: str | None = None,
) -> None:
    """Plot APY vs initial investment (budget) to show dilution effect.

    Args:
        budgets: List of budget sizes tested.
        apys: Corresponding annualized APY values (decimal).
        title: Plot title.
        save_path: Output file path.
    """
    fig, ax = plt.subplots(figsize=FIGSIZE_SQUARE)
    ax.semilogx(budgets, [a * 100 for a in apys], "o-", linewidth=2, markersize=6)
    ax.set_title(title, fontsize=13)
    ax.set_xlabel("Budget (log scale)")
    ax.set_ylabel("Annualized APY (%)")
    ax.grid(True, which="both", alpha=0.3)
    _save_or_show(fig, save_path)


def plot_kink_objective_slice(
    eval_df: pd.DataFrame,
    title: str = "Objective Around Kink",
    save_path: str | None = None,
) -> None:
    """Plot the objective value on both sides of the kink.

    Args:
        eval_df: Output from evaluate_objective_around_kink.
        title: Plot title.
        save_path: Output file path.
    """
    fig, ax = plt.subplots(figsize=FIGSIZE_SQUARE)
    for _, row in eval_df.iterrows():
        eps = row["epsilon"]
        f_kink = row["f_kink"]
        f_minus = row.get("f_minus", np.nan)
        f_plus = row.get("f_plus", np.nan)
        ax.axhline(f_kink, color="red", linestyle="--", alpha=0.5, label=f"f(x_kink)={f_kink:.4f}" if _ == 0 else "")
        if not np.isnan(f_minus):
            ax.scatter([-eps], [f_minus], label=f"f(x_kink - {eps:.2e})")
        if not np.isnan(f_plus):
            ax.scatter([eps], [f_plus], label=f"f(x_kink + {eps:.2e})")

    ax.set_title(title)
    ax.set_xlabel("Perturbation from kink (epsilon)")
    ax.set_ylabel("Market objective f(x)")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)
    _save_or_show(fig, save_path)


def plot_solver_comparison_bar(
    methods: list[str],
    apys: list[float],
    runtimes: list[float],
    title: str = "Solver Comparison",
    save_path: str | None = None,
) -> None:
    """Bar charts comparing solver APY and runtime.

    Args:
        methods: Method names.
        apys: Annualized APY values (decimal) per method.
        runtimes: Wall-clock runtimes (seconds) per method.
        title: Overall figure title.
        save_path: Output file path.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=FIGSIZE_WIDE)
    colors = plt.cm.Set2.colors

    # APY bar
    bars1 = ax1.bar(methods, [a * 100 for a in apys], color=colors[:len(methods)])
    ax1.set_title("Annualized APY by Method")
    ax1.set_ylabel("APY (%)")
    ax1.set_xticklabels(methods, rotation=20, ha="right")
    for bar, val in zip(bars1, apys):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f"{val*100:.2f}%",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax1.grid(True, axis="y", alpha=0.3)

    # Runtime bar
    bars2 = ax2.bar(methods, [t * 1000 for t in runtimes], color=colors[:len(methods)])
    ax2.set_title("Runtime by Method")
    ax2.set_ylabel("Runtime (ms)")
    ax2.set_xticklabels(methods, rotation=20, ha="right")
    for bar, val in zip(bars2, runtimes):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.001,
            f"{val*1000:.2f}ms",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax2.grid(True, axis="y", alpha=0.3)

    fig.suptitle(title, fontsize=13)
    plt.tight_layout()
    _save_or_show(fig, save_path)


def plot_kink_grid_results(
    grid_df: pd.DataFrame,
    title: str = "Kink Non-Optimality Grid",
    save_path: str | None = None,
) -> None:
    """Plot heatmap-style summary of kink non-optimality grid results.

    Args:
        grid_df: Output from run_kink_nonoptimality_grid.
        title: Plot title.
        save_path: Output file path.
    """
    if grid_df.empty:
        logger.warning("Empty grid DataFrame, skipping kink grid plot.")
        return

    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE_WIDE)

    # Left: Slope condition holds vs interval empty
    sc_true = grid_df[grid_df["slope_condition_holds"]]
    sc_false = grid_df[~grid_df["slope_condition_holds"]]

    ax = axes[0]
    ax.scatter(
        sc_true["r_slope2"], sc_true["r_slope1"],
        c=sc_true["interval_empty"].astype(int),
        cmap="RdYlGn", vmin=0, vmax=1, alpha=0.7,
        label="Slope cond. holds",
    )
    ax.scatter(
        sc_false["r_slope2"], sc_false["r_slope1"],
        marker="x", c="blue", alpha=0.7, label="Slope cond. violated",
    )
    ax.set_xlabel("r_slope2")
    ax.set_ylabel("r_slope1")
    ax.set_title("Interval Empty (green=empty, red=nonempty)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Right: Fraction of locally dominated cases
    ax2 = axes[1]
    for sc_val, label, color in [(True, "Slope cond. holds", "green"), (False, "Slope cond. violated", "red")]:
        sub = grid_df[grid_df["slope_condition_holds"] == sc_val]
        if not sub.empty:
            dominated_frac = sub["locally_dominated_any_eps"].mean()
            ax2.bar(label, dominated_frac * 100, color=color, alpha=0.7)
    ax2.set_ylabel("% cases with kink domination")
    ax2.set_title("Local Dominance at Kink")
    ax2.set_ylim(0, 110)
    ax2.grid(True, axis="y", alpha=0.3)

    fig.suptitle(title, fontsize=13)
    plt.tight_layout()
    _save_or_show(fig, save_path)
