"""Exp 3: Empirical Morpho USDC backtest with daily rebalancing.

Applies the adaptive-to-kinked closed-form lender-side optimizer daily
to prime-inspired (3 markets) and core-inspired (10 markets) USDC universes.
Benchmarks against 100% USDC/cbBTC.

DOCUMENTED ASSUMPTIONS:
- External yield r = 0.0 (source not specified in paper).
- APY convention: daily_return = objective/budget/365, annualized via compounding.
- Market bounds: x_min=0, x_max=budget (paper does not specify alternative bounds).
- Trailing 1-day moving average of supply_assets, borrow_assets, rate_at_target.
- Synthetic data fallback used if Morpho GraphQL is unavailable.
"""

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.backtests.usdc_backtest import DailyLenderBacktest, summarize_apy
from src.data.morpho_graphql import MorphoGraphQLClient, fetch_or_generate_panel
from src.data.usdc_universes import (
    USDC_BENCHMARK_MARKET_ID,
    USDC_BENCHMARK_MARKET_NAME,
    USDC_CORE_MARKETS,
    USDC_PRIME_MARKETS,
)
from src.reporting.plots import plot_allocation_paths, plot_apy_comparison

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
RESULTS_DIR.mkdir(exist_ok=True)

START_DATE = "2026-01-01"
END_DATE = "2026-04-01"
BUDGET_LOW = 100_000.0       # 100k USDC
BUDGET_HIGH = 100_000_000.0  # 100M USDC
R_EXTERNAL = 0.0              # ASSUMPTION: no external yield

# Paper headline APY targets for reference (from paper Table/text)
PAPER_APY_TARGETS = {
    "prime_low":  0.033,
    "core_low":   0.055,
    "benchmark_low": 0.033,
    "prime_high": 0.024,
    "core_high":  0.028,
    "benchmark_high": 0.022,
}


def run_exp3():
    """Run USDC backtest for all universe/budget combinations."""
    logger.info("=" * 60)
    logger.info("EXP 3: Morpho USDC Backtest")
    logger.info("=" * 60)

    # ── Fetch data ───────────────────────────────────────────────────────────
    logger.info(f"\nFetching data {START_DATE} to {END_DATE} ...")
    client = MorphoGraphQLClient()
    all_markets = list({m["market_id"]: m for m in USDC_PRIME_MARKETS + USDC_CORE_MARKETS}.values())

    panel = fetch_or_generate_panel(
        all_markets, START_DATE, END_DATE, client=client,
        use_synthetic_fallback=True,
        base_supply=1e8,
        base_utilization=0.88,
        base_rate_target=0.055,
        seed=42,
    )

    logger.info(f"Panel: {len(panel)} rows, {panel['market_id'].nunique()} markets, "
                f"date range {panel['date'].min()} - {panel['date'].max()}")

    # ── Run backtests ────────────────────────────────────────────────────────
    strategies: dict[str, pd.DataFrame] = {}
    backtest_results: dict[str, pd.DataFrame] = {}

    configs = {
        "prime_lowcap":  (USDC_PRIME_MARKETS, BUDGET_LOW),
        "prime_highcap": (USDC_PRIME_MARKETS, BUDGET_HIGH),
        "core_lowcap":   (USDC_CORE_MARKETS, BUDGET_LOW),
        "core_highcap":  (USDC_CORE_MARKETS, BUDGET_HIGH),
    }

    for name, (markets, budget) in configs.items():
        logger.info(f"\n--- Running {name} (budget={budget:,.0f} USDC) ---")
        bt = DailyLenderBacktest(
            markets_config=markets,
            budget=budget,
            r_external=R_EXTERNAL,
            window_days=1,
        )
        raw = bt.run(panel, START_DATE, END_DATE)
        if raw.empty:
            logger.warning(f"No results for {name}")
            continue

        ret = bt.compute_realized_returns(raw)
        strategies[name] = ret
        backtest_results[name] = raw

        apy = float(ret["annualized_apy"].iloc[-1]) * 100 if not ret.empty else 0
        logger.info(f"{name}: Annualized APY = {apy:.2f}%")

        # Save raw results
        raw.to_csv(RESULTS_DIR / f"exp3_{name}_raw.csv", index=False)
        ret.to_csv(RESULTS_DIR / f"exp3_{name}_returns.csv", index=False)

    # ── Benchmark: 100% USDC/cbBTC ──────────────────────────────────────────
    logger.info("\n--- Benchmark: 100% USDC/cbBTC ---")
    bt_dummy = DailyLenderBacktest(markets_config=USDC_PRIME_MARKETS, budget=BUDGET_LOW, r_external=R_EXTERNAL)

    for cap_label, budget in [("lowcap", BUDGET_LOW), ("highcap", BUDGET_HIGH)]:
        bmk_ret = bt_dummy.benchmark_passive(panel, USDC_BENCHMARK_MARKET_ID, START_DATE, END_DATE)
        if not bmk_ret.empty:
            key = f"benchmark_{cap_label}"
            strategies[key] = bmk_ret
            apy = float(bmk_ret["annualized_apy"].iloc[-1]) * 100
            logger.info(f"Benchmark {cap_label}: APY = {apy:.2f}%")
            bmk_ret.to_csv(RESULTS_DIR / f"exp3_{key}_returns.csv", index=False)

    # ── Summary table ────────────────────────────────────────────────────────
    summary = summarize_apy(strategies)
    summary["paper_target_pct"] = summary["strategy"].map(
        lambda s: PAPER_APY_TARGETS.get(s, float("nan")) * 100
    )
    summary["gap_vs_paper_pp"] = summary["annualized_apy_pct"] - summary["paper_target_pct"]

    logger.info("\nAPY Summary:")
    print(summary.to_string(index=False))
    summary.to_csv(RESULTS_DIR / "exp3_apy_summary.csv", index=False)

    # ── Plots ────────────────────────────────────────────────────────────────
    # Allocation paths for low-cap runs
    for name in ["prime_lowcap", "core_lowcap"]:
        if name in backtest_results:
            raw = backtest_results[name]
            market_names_here = [m["market_name"] for m in (USDC_PRIME_MARKETS if "prime" in name else USDC_CORE_MARKETS)]
            plot_allocation_paths(
                raw, market_names_here,
                title=f"Exp 3: {name} allocation path",
                save_path=str(RESULTS_DIR / f"exp3_{name}_alloc_path.png"),
            )

    # APY comparison low cap
    low_strats = {k: v for k, v in strategies.items() if "lowcap" in k or k == "benchmark_lowcap"}
    if low_strats:
        plot_apy_comparison(low_strats, "Exp 3: Low-cap APY comparison",
                            save_path=str(RESULTS_DIR / "exp3_lowcap_apy_comparison.png"))

    # APY comparison high cap
    high_strats = {k: v for k, v in strategies.items() if "highcap" in k or k == "benchmark_highcap"}
    if high_strats:
        plot_apy_comparison(high_strats, "Exp 3: High-cap APY comparison",
                            save_path=str(RESULTS_DIR / "exp3_highcap_apy_comparison.png"))

    logger.info(f"\nAll results saved to {RESULTS_DIR}")
    return summary


if __name__ == "__main__":
    summary = run_exp3()
    print("\nFinal APY Summary:")
    print(summary.to_string(index=False))
