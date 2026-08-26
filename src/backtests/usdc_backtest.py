"""Daily lender-side allocation backtest engine.

Implements the empirical backtest loop from the paper:
- Daily rebalancing using adaptive-to-kinked optimizer
- Trailing one-day moving averages as optimizer inputs
- Performance measured as annualized yield from lender cash-flow formula

APY Convention (documented assumption):
    daily_return_i = objective_value_i / budget / 365
    cumulative_return = prod(1 + daily_return_i) - 1
    annualized_apy = (1 + cumulative_return)^(365/n_days) - 1

External yield r:
    ASSUMPTION: r = 0.0 (no external yield allocation modeled).
    This is a conservative implementation assumption since the paper's
    external yield source is not specified. Document and sensitivity-test.
"""

import logging
from typing import Any

import numpy as np
import pandas as pd

from src.data.usdc_universes import MORPHO_U_STAR, MORPHO_K_D
from src.features.smoothing import prepare_daily_inputs
from src.solvers.adaptive_wrapper import AdaptiveSolver

logger = logging.getLogger(__name__)


class DailyLenderBacktest:
    """Daily rebalancing lender-side backtest using adaptive-to-kinked optimization.

    Attributes:
        markets_config: List of {market_id, market_name} dicts for the universe.
        budget: Total capital (xi).
        r_external: External fixed yield (default 0.0).
        u_star: Morpho target utilization (default 0.9).
        k_d: Morpho adaptive curve speed (default 4.0).
        x_min_frac: Minimum allocation as fraction of budget (default 0.0).
        x_max_frac: Maximum allocation as fraction of budget (default 1.0).
        window_days: Trailing moving average window (default 1).
    """

    def __init__(
        self,
        markets_config: list[dict[str, Any]],
        budget: float,
        r_external: float = 0.0,
        u_star: float = MORPHO_U_STAR,
        k_d: float = MORPHO_K_D,
        x_min_frac: float = 0.0,
        x_max_frac: float = 1.0,
        window_days: int = 1,
    ) -> None:
        self.markets_config = markets_config
        self.budget = budget
        self.r_external = r_external
        self.u_star = u_star
        self.k_d = k_d
        self.x_min_frac = x_min_frac
        self.x_max_frac = x_max_frac
        self.window_days = window_days
        self._solver = AdaptiveSolver(u_star=u_star, k_d=k_d)

    def run(
        self,
        panel: pd.DataFrame,
        start_date: str,
        end_date: str,
    ) -> pd.DataFrame:
        """Run the daily backtest from start_date to end_date.

        For each trading day:
        1. Extract trailing moving-average market inputs.
        2. Convert adaptive parameters to static kinked model.
        3. Solve the allocation problem.
        4. Record results.

        Args:
            panel: Daily panel DataFrame with market data.
            start_date: Backtest start date "YYYY-MM-DD".
            end_date: Backtest end date "YYYY-MM-DD".

        Returns:
            DataFrame with daily backtest results.
        """
        trading_days = pd.date_range(start=start_date, end=end_date, freq="D")
        results = []
        market_names = [m["market_name"] for m in self.markets_config]

        for date in trading_days:
            day_inputs = prepare_daily_inputs(
                panel, date, self.markets_config, self.window_days
            )

            if day_inputs.empty or len(day_inputs) == 0:
                logger.info(f"Skipping {date.date()}: no market data available.")
                continue

            # Build solver input list
            markets_data = []
            active_names = []
            for _, row in day_inputs.iterrows():
                S_bar = row["S_bar"]
                B_bar = row["B_bar"]
                r_target = row["rate_at_target"]

                if r_target <= 0:
                    logger.warning(f"Non-positive r_target={r_target:.4f} for {row['market_name']} on {date.date()}")
                    r_target = max(r_target, 1e-6)

                markets_data.append({
                    "S_bar": S_bar,
                    "B_bar": B_bar,
                    "r_target": r_target,
                    "x_min": self.x_min_frac * self.budget,
                    "x_max": self.x_max_frac * self.budget,
                    "market_id": row["market_id"],
                })
                active_names.append(row["market_name"])

            if not markets_data:
                continue

            try:
                sol = self._solver.solve(markets_data, self.budget, self.r_external)
            except Exception as e:
                logger.warning(f"Solver failed on {date.date()}: {e}")
                continue

            row_dict: dict[str, Any] = {
                "date": date,
                "objective_value": sol["objective_value"],
                "x0": sol["x0"],
                "lambda_star": sol["lambda_star"],
                "n_markets": len(markets_data),
                "budget": self.budget,
                "satisfied_budget": sol["satisfied_budget"],
            }
            # Record per-market allocations
            for i, name in enumerate(active_names):
                alloc = sol["allocations"][i] if i < len(sol["allocations"]) else 0.0
                row_dict[f"alloc_{name}"] = alloc

            # Pad missing markets with 0
            for name in market_names:
                if f"alloc_{name}" not in row_dict:
                    row_dict[f"alloc_{name}"] = 0.0

            results.append(row_dict)

        return pd.DataFrame(results)

    def compute_realized_returns(
        self,
        results_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Compute daily and cumulative returns from backtest results.

        APY convention (documented assumption):
            daily_return = objective_value / budget / 365
            annualized_apy = (1 + total_return)^(365/n_days) - 1

        Args:
            results_df: Output from run().

        Returns:
            DataFrame with date, daily_return, cumulative_return, annualized_apy.
        """
        if results_df.empty:
            return pd.DataFrame()

        df = results_df[["date", "objective_value", "budget"]].copy()
        df["daily_return"] = df["objective_value"] / df["budget"] / 365.0
        df["cumulative_return"] = (1.0 + df["daily_return"]).cumprod() - 1.0
        n_days = len(df)
        if n_days > 0:
            total_return = df["cumulative_return"].iloc[-1]
            df["annualized_apy"] = (1.0 + total_return) ** (365.0 / n_days) - 1.0
        else:
            df["annualized_apy"] = 0.0
        return df

    def benchmark_passive(
        self,
        panel: pd.DataFrame,
        benchmark_market_id: str,
        start_date: str,
        end_date: str,
    ) -> pd.DataFrame:
        """Run passive 100% benchmark allocation to a single market.

        For each day, allocates the full budget to the benchmark market and
        records the daily supply APY-based return.

        ASSUMPTION: daily_return = supply_apy / 365. If supply_apy is not
        available, uses the adaptive model supply rate at observed utilization.

        Args:
            panel: Daily panel with market data.
            benchmark_market_id: Market ID for 100% benchmark.
            start_date: Start date.
            end_date: End date.

        Returns:
            Return DataFrame with same structure as compute_realized_returns.
        """
        trading_days = pd.date_range(start=start_date, end=end_date, freq="D")
        bmk_panel = panel[panel["market_id"] == benchmark_market_id].copy()
        bmk_panel = bmk_panel.sort_values("date")

        rows = []
        for date in trading_days:
            day_data = bmk_panel[bmk_panel["date"] <= date]
            if day_data.empty:
                continue
            latest = day_data.iloc[-1]

            supply_apy = float(latest.get("supply_apy", 0) or 0)
            if supply_apy <= 0:
                # Compute from rate_at_target and utilization
                r_target = float(latest.get("rate_at_target", 0) or 0)
                util = float(latest.get("utilization", 0) or 0)
                supply_apy = util * r_target

            daily_ret = supply_apy / 365.0
            rows.append({"date": date, "daily_return": daily_ret, "supply_apy": supply_apy})

        if not rows:
            return pd.DataFrame()

        df = pd.DataFrame(rows)
        df["cumulative_return"] = (1.0 + df["daily_return"]).cumprod() - 1.0
        n_days = len(df)
        total_return = df["cumulative_return"].iloc[-1]
        df["annualized_apy"] = (1.0 + total_return) ** (365.0 / n_days) - 1.0
        return df


def summarize_apy(
    strategy_returns: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Build an APY summary table for multiple strategies.

    Args:
        strategy_returns: Dict mapping strategy name to return DataFrame from
            compute_realized_returns or benchmark_passive.

    Returns:
        Summary DataFrame with strategy name and annualized APY.
    """
    rows = []
    for name, df in strategy_returns.items():
        if df.empty or "annualized_apy" not in df.columns:
            apy = float("nan")
        else:
            apy = float(df["annualized_apy"].iloc[-1])
        rows.append({"strategy": name, "annualized_apy": apy, "annualized_apy_pct": apy * 100})
    return pd.DataFrame(rows)
