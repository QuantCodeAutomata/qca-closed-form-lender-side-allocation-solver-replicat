"""Kink non-optimality analysis for exp_2.

Verifies the paper's theoretical corollary that exact-kink allocations
are never optimal under the usual slope condition:
    r_slope2 / (1 - u*) > r_slope1 / u*

Key quantities:
    x_kink = B/u* - S  (allocation landing exactly at utilization kink)
    lambda_i^1 = u* * ((u*/u_bar)*(r_base+r_slope1) + r_slope1*(u*/u_bar - 1))
    lambda_i^2 = u* * ((u*/u_bar)*(r_base+r_slope1) + (r_slope2*u*/(1-u*))*(u*/u_bar - 1))

Under the slope condition, lambda_i^1 > lambda_i^2, so no lambda can lie in
[lambda_i^1, lambda_i^2], meaning exact-kink optimality is impossible.
"""

import logging
from typing import Any

import numpy as np
import pandas as pd

from src.models.interest_rate_models import KinkedMarket

logger = logging.getLogger(__name__)


def compute_kink_allocation(market: KinkedMarket) -> float:
    """Allocation that brings the market exactly to the utilization kink.

    x_kink = B / u* - S

    Args:
        market: KinkedMarket instance.

    Returns:
        x_kink value (may be negative if market is already above kink).
    """
    return market.x_kink


def compute_lambda_thresholds(market: KinkedMarket) -> tuple[float, float]:
    """Compute lambda thresholds for exact-kink optimality.

    lam1 = u* * ((u*/u_bar)*(r_base + r_slope1) + r_slope1*(u*/u_bar - 1))
    lam2 = u* * ((u*/u_bar)*(r_base + r_slope1) + (r_slope2*u*/(1-u*))*(u*/u_bar - 1))

    Exact-kink optimality requires lambda in [lam1, lam2].
    Under the usual slope condition, lam1 > lam2 so this interval is empty.

    Args:
        market: KinkedMarket instance.

    Returns:
        (lam1, lam2) threshold pair.
    """
    lam1 = market.lambda_threshold_1()
    lam2 = market.lambda_threshold_2()
    return lam1, lam2


def slope_condition_holds(market: KinkedMarket) -> bool:
    """Check whether the usual slope condition holds.

    Condition: r_slope2 / (1 - u*) > r_slope1 / u*

    Args:
        market: KinkedMarket instance.

    Returns:
        True if the slope condition is satisfied.
    """
    return market.slope_condition_holds()


def threshold_interval_empty(market: KinkedMarket) -> bool:
    """Check whether the interval [lam1, lam2] is empty (i.e., lam1 > lam2).

    Under the slope condition, lam1 > lam2, making exact-kink optimality impossible.

    Args:
        market: KinkedMarket instance.

    Returns:
        True if lam1 > lam2 (interval is empty).
    """
    lam1, lam2 = compute_lambda_thresholds(market)
    return lam1 > lam2


def evaluate_objective_around_kink(
    market: KinkedMarket,
    epsilons: list[float],
) -> pd.DataFrame:
    """Evaluate the market objective on both sides of the kink allocation.

    For each epsilon in epsilons, computes:
        f(x_kink - epsilon)   [below kink]
        f(x_kink)             [exactly at kink]
        f(x_kink + epsilon)   [above kink]

    Then checks whether the kink point is locally dominated (i.e., either
    side strictly improves the objective).

    Args:
        market: KinkedMarket instance with u_bar >= u_star (kink is reachable).
        epsilons: List of positive perturbation magnitudes.

    Returns:
        DataFrame with columns: epsilon, f_minus, f_kink, f_plus,
        locally_dominated, improvement_direction.
    """
    x_kink = market.x_kink
    f_kink = market.market_objective(max(x_kink, market.x_min))

    rows = []
    for eps in epsilons:
        x_lo = max(x_kink - eps, market.x_min)
        x_hi = min(x_kink + eps, market.x_max)

        f_minus = market.market_objective(x_lo) if x_lo >= market.x_min else np.nan
        f_plus = market.market_objective(x_hi) if x_hi <= market.x_max else np.nan

        dominated = False
        direction = "none"

        if not np.isnan(f_minus) and f_minus > f_kink + 1e-12:
            dominated = True
            direction = "below_kink"
        if not np.isnan(f_plus) and f_plus > f_kink + 1e-12:
            dominated = True
            direction = "above_kink" if direction == "none" else "both"

        rows.append({
            "epsilon": eps,
            "f_minus": f_minus,
            "f_kink": f_kink,
            "f_plus": f_plus,
            "locally_dominated": dominated,
            "improvement_direction": direction,
        })

    return pd.DataFrame(rows)


def run_kink_nonoptimality_grid(
    u_bar_values: list[float],
    r_slope1_values: list[float],
    r_slope2_values: list[float],
    S_bar: float = 1000.0,
    u_star: float = 0.9,
    r_base: float = 0.0,
    epsilons: list[float] | None = None,
    budget: float = 1000.0,
) -> pd.DataFrame:
    """Run the kink non-optimality check across a parameter grid.

    Only tests markets with u_bar >= u_star (kink is reachable from above).

    Args:
        u_bar_values: Grid of pre-trade utilizations to test.
        r_slope1_values: Grid of pre-kink slope values.
        r_slope2_values: Grid of post-kink slope values.
        S_bar: Supplied liquidity (fixed across grid).
        u_star: Target utilization.
        r_base: Base borrow rate.
        epsilons: Perturbation magnitudes (default: [1e-2, 1e-4, 1e-6] * S_bar).
        budget: Total budget for x_max bound.

    Returns:
        DataFrame with one row per (u_bar, r_slope1, r_slope2) combination,
        containing threshold values, interval emptiness, and local dominance flags.
    """
    if epsilons is None:
        epsilons = [1e-2 * S_bar, 1e-4 * S_bar, 1e-6 * S_bar]

    rows = []
    for u_bar in u_bar_values:
        if u_bar < u_star:
            continue  # kink not reachable from current position

        B_bar = u_bar * S_bar
        for r_s1 in r_slope1_values:
            for r_s2 in r_slope2_values:
                try:
                    market = KinkedMarket(
                        S_bar=S_bar,
                        B_bar=B_bar,
                        u_star=u_star,
                        r_base=r_base,
                        r_slope1=r_s1,
                        r_slope2=r_s2,
                        x_min=0.0,
                        x_max=budget,
                    )
                except AssertionError as e:
                    logger.warning(f"Invalid market params u_bar={u_bar}, r_s1={r_s1}, r_s2={r_s2}: {e}")
                    continue

                lam1, lam2 = compute_lambda_thresholds(market)
                sc_holds = slope_condition_holds(market)
                interval_empty = threshold_interval_empty(market)

                obj_df = evaluate_objective_around_kink(market, epsilons)
                any_dominated = obj_df["locally_dominated"].any()

                row: dict[str, Any] = {
                    "u_bar": u_bar,
                    "r_slope1": r_s1,
                    "r_slope2": r_s2,
                    "slope_condition_holds": sc_holds,
                    "lam1": lam1,
                    "lam2": lam2,
                    "interval_empty": interval_empty,
                    "x_kink": market.x_kink,
                    "locally_dominated_any_eps": any_dominated,
                }
                for i, eps in enumerate(epsilons):
                    row[f"dominated_eps_{i+1}"] = bool(obj_df.iloc[i]["locally_dominated"]) if i < len(obj_df) else False

                rows.append(row)

    return pd.DataFrame(rows)
