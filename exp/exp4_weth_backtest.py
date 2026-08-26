"""Exp 4: Empirical Morpho WETH appendix backtest.

Applies daily adaptive-to-kinked optimization to the four largest WETH markets
over 2026-01-01 to 2026-04-01. Qualitative replication of capacity-aware
allocation behavior; exact APY targets unavailable (budget not specified in paper).

DOCUMENTED ASSUMPTIONS:
- WETH budgets: small=1_000, medium=100_000, large=10_000_000 (WETH).
  These are implementation assumptions since the paper does not state WETH budgets.
- External yield r = 0.0 (same as USDC experiment).
- APY convention: same as exp_3.
- Synthetic data fallback if GraphQL unavailable.
"""

import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.backtests.usdc_backtest import DailyLenderBacktest, summarize_apy
from src.data.morpho_graphql import MorphoGraphQLClient, fetch_or_generate_panel
from src.data.usdc_universes import WETH_MARKETS
from src.reporting.plots import plot_allocation_paths, plot_apy_comparison

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
RESULTS_DIR.mkdir(exist_ok=True)

START_DATE = "2026-01-01"
END_DATE = "2026-04-01"
R_EXTERNAL = 0.0

# ASSUMPTION: candidate WETH budgets (not specified in paper)
WETH_BUDGETS = {
    "small":  1_000.0,
    "medium": 100_000.0,
    "large":  10_000_000.0,
}


def run_exp4():
    """Run WETH backtest for three candidate budget sizes."""
    logger.info("=" * 60)
    logger.info("EXP 4: Morpho WETH Appendix Backtest")
    logger.info("=" * 60)

    # ── Fetch data ───────────────────────────────────────────────────────────
    logger.info(f"\nFetching WETH market data {START_DATE} to {END_DATE} ...")
    client = MorphoGraphQLClient()
    panel = fetch_or_generate_panel(
        WETH_MARKETS, START_DATE, END_DATE, client=client,
        use_synthetic_fallback=True,
        base_supply=5e4,          # WETH markets smaller than USDC
        base_utilization=0.87,
        base_rate_target=0.03,    # ~3% WETH borrow rate
        seed=99,
    )

    logger.info(f"Panel: {len(panel)} rows, {panel['market_id'].nunique()} markets")

    strategies: dict[str, pd.DataFrame] = {}
    backtest_results: dict[str, pd.DataFrame] = {}

    for label, budget in WETH_BUDGETS.items():
        logger.info(f"\n--- WETH {label} (budget={budget:,.1f} WETH) ---")
        bt = DailyLenderBacktest(
            markets_config=WETH_MARKETS,
            budget=budget,
            r_external=R_EXTERNAL,
            window_days=1,
        )
        raw = bt.run(panel, START_DATE, END_DATE)
        if raw.empty:
            logger.warning(f"No results for WETH {label}")
            continue

        ret = bt.compute_realized_returns(raw)
        key = f"weth_{label}"
        strategies[key] = ret
        backtest_results[key] = raw

        apy = float(ret["annualized_apy"].iloc[-1]) * 100 if not ret.empty else 0
        logger.info(f"WETH {label}: Annualized APY = {apy:.2f}%")

        raw.to_csv(RESULTS_DIR / f"exp4_weth_{label}_raw.csv", index=False)
        ret.to_csv(RESULTS_DIR / f"exp4_weth_{label}_returns.csv", index=False)

    # ── Summary ──────────────────────────────────────────────────────────────
    summary = summarize_apy(strategies)
    logger.info("\nAPY Summary:")
    print(summary.to_string(index=False))
    summary.to_csv(RESULTS_DIR / "exp4_weth_apy_summary.csv", index=False)

    # ── Plots ────────────────────────────────────────────────────────────────
    market_names = [m["market_name"] for m in WETH_MARKETS]

    # Allocation paths per budget
    for key, raw in backtest_results.items():
        plot_allocation_paths(
            raw, market_names,
            title=f"Exp 4: WETH allocation path ({key})",
            save_path=str(RESULTS_DIR / f"exp4_{key}_alloc_path.png"),
        )

    # Capacity-sensitivity APY plot
    budget_vals = [WETH_BUDGETS[b] for b in ["small", "medium", "large"]]
    apy_vals = []
    for b in ["small", "medium", "large"]:
        key = f"weth_{b}"
        if key in strategies and not strategies[key].empty:
            apy_vals.append(float(strategies[key]["annualized_apy"].iloc[-1]))
        else:
            apy_vals.append(float("nan"))

    if len(apy_vals) == len(budget_vals):
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.semilogx(budget_vals, [a * 100 for a in apy_vals], "o-", linewidth=2, markersize=8)
        ax.set_xlabel("Budget (WETH, log scale)")
        ax.set_ylabel("Annualized APY (%)")
        ax.set_title("Exp 4: WETH APY vs Budget (capacity dilution)")
        ax.grid(True, which="both", alpha=0.3)
        fig.savefig(str(RESULTS_DIR / "exp4_weth_apy_vs_budget.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)

    # APY comparison across budget sizes
    if strategies:
        plot_apy_comparison(strategies, "Exp 4: WETH APY across budget sizes",
                            save_path=str(RESULTS_DIR / "exp4_weth_apy_comparison.png"))

    # Allocation concentration: show how dominant markets absorb larger budgets
    logger.info("\n--- Allocation Concentration Analysis ---")
    for key in [f"weth_{b}" for b in ["small", "medium", "large"]]:
        if key not in backtest_results:
            continue
        raw = backtest_results[key]
        alloc_cols = [f"alloc_{m}" for m in market_names if f"alloc_{m}" in raw.columns]
        if alloc_cols and not raw.empty:
            last_row = raw.iloc[-1]
            total = float(last_row.get("budget", 1))
            logger.info(f"\n{key} last-day allocations:")
            for col in alloc_cols:
                pct = float(last_row[col]) / total * 100
                logger.info(f"  {col}: {float(last_row[col]):.2f} WETH ({pct:.1f}%)")

    logger.info(f"\nAll results saved to {RESULTS_DIR}")
    return summary


if __name__ == "__main__":
    summary = run_exp4()
    print("\nFinal WETH APY Summary:")
    print(summary.to_string(index=False))
