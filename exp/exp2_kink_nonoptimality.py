"""Exp 2: Numerical verification of kink non-optimality theorem.

Tests that exact-kink allocations are not optimal under the slope condition
r_slope2/(1-u*) > r_slope1/u*, by:
1. Computing lambda thresholds and verifying interval emptiness.
2. Evaluating objective locally around the kink.
3. Running a full parameter grid and summarizing results.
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

from src.analysis.kink_checks import (
    compute_kink_allocation,
    compute_lambda_thresholds,
    evaluate_objective_around_kink,
    run_kink_nonoptimality_grid,
    slope_condition_holds,
    threshold_interval_empty,
)
from src.models.interest_rate_models import KinkedMarket
from src.reporting.plots import plot_kink_grid_results

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def run_exp2():
    """Run the kink non-optimality verification experiment."""
    logger.info("=" * 60)
    logger.info("EXP 2: Kink Non-Optimality Verification")
    logger.info("=" * 60)

    results = []

    # ── Case 1: Slope condition holds ───────────────────────────────────────
    logger.info("\n--- Case 1: Slope condition holds (r_slope2/(1-u*) > r_slope1/u*) ---")
    S_bar = 1000.0
    B_bar = 950.0   # u_bar = 0.95 > u* = 0.9
    u_star = 0.9
    r_base = 0.0
    r_slope1 = 0.05   # r_slope1/u* = 0.0556
    r_slope2 = 0.60   # r_slope2/(1-u*) = 6.0  >> 0.0556
    budget = 1000.0

    mkt1 = KinkedMarket(
        S_bar=S_bar, B_bar=B_bar, u_star=u_star,
        r_base=r_base, r_slope1=r_slope1, r_slope2=r_slope2,
        x_min=0.0, x_max=budget, market_id="SC-HOLDS"
    )

    lam1, lam2 = compute_lambda_thresholds(mkt1)
    sc = slope_condition_holds(mkt1)
    empty = threshold_interval_empty(mkt1)
    x_kink = compute_kink_allocation(mkt1)
    eps_vals = [1e-2 * S_bar, 1e-4 * S_bar, 1e-6 * S_bar]
    obj_df = evaluate_objective_around_kink(mkt1, eps_vals)

    logger.info(f"u_bar={mkt1.u_bar:.3f}, u*={u_star}, x_kink={x_kink:.4f}")
    logger.info(f"lam1={lam1:.6f}, lam2={lam2:.6f}")
    logger.info(f"Slope condition holds: {sc}")
    logger.info(f"Interval [lam1, lam2] empty (lam1 > lam2): {empty}")
    logger.info("\nObjective around kink:")
    print(obj_df[["epsilon", "f_minus", "f_kink", "f_plus", "locally_dominated"]].to_string(index=False))

    results.append({
        "case": "Slope condition HOLDS",
        "u_bar": mkt1.u_bar,
        "r_slope1": r_slope1,
        "r_slope2": r_slope2,
        "slope_condition_holds": sc,
        "lam1": lam1,
        "lam2": lam2,
        "interval_empty": empty,
        "x_kink": x_kink,
        "any_dominated": obj_df["locally_dominated"].any(),
    })

    # ── Case 2: Slope condition violated (negative control) ─────────────────
    logger.info("\n--- Case 2: Slope condition VIOLATED (negative control) ---")
    r_slope2_viol = 0.003  # r_slope2/(1-u*) = 0.03 < r_slope1/u* = 0.0556

    mkt2 = KinkedMarket(
        S_bar=S_bar, B_bar=B_bar, u_star=u_star,
        r_base=r_base, r_slope1=r_slope1, r_slope2=r_slope2_viol,
        x_min=0.0, x_max=budget, market_id="SC-VIOLATED"
    )
    lam1_v, lam2_v = compute_lambda_thresholds(mkt2)
    sc_v = slope_condition_holds(mkt2)
    empty_v = threshold_interval_empty(mkt2)
    obj_df_v = evaluate_objective_around_kink(mkt2, eps_vals)

    logger.info(f"lam1={lam1_v:.6f}, lam2={lam2_v:.6f}")
    logger.info(f"Slope condition holds: {sc_v}")
    logger.info(f"Interval empty: {empty_v}")
    logger.info("\nObjective around kink:")
    print(obj_df_v[["epsilon", "f_minus", "f_kink", "f_plus", "locally_dominated"]].to_string(index=False))

    results.append({
        "case": "Slope condition VIOLATED",
        "u_bar": mkt2.u_bar,
        "r_slope1": r_slope1,
        "r_slope2": r_slope2_viol,
        "slope_condition_holds": sc_v,
        "lam1": lam1_v,
        "lam2": lam2_v,
        "interval_empty": empty_v,
        "x_kink": mkt2.x_kink,
        "any_dominated": obj_df_v["locally_dominated"].any(),
    })

    # ── Case 3: Grid sweep ───────────────────────────────────────────────────
    logger.info("\n--- Case 3: Parameter grid sweep ---")
    u_bar_vals = [0.90, 0.92, 0.95, 0.98]
    r_s1_vals = [0.03, 0.05, 0.07]
    r_s2_vals = [0.003, 0.05, 0.30, 0.60]

    grid_df = run_kink_nonoptimality_grid(
        u_bar_values=u_bar_vals,
        r_slope1_values=r_s1_vals,
        r_slope2_values=r_s2_vals,
        S_bar=1000.0,
        u_star=0.9,
        r_base=0.0,
        budget=1000.0,
    )

    n_sc_holds = grid_df["slope_condition_holds"].sum()
    n_sc_viol = (~grid_df["slope_condition_holds"]).sum()
    n_empty_given_holds = grid_df[grid_df["slope_condition_holds"]]["interval_empty"].sum()
    n_dominated_given_holds = grid_df[grid_df["slope_condition_holds"]]["locally_dominated_any_eps"].sum()

    logger.info(f"Grid size: {len(grid_df)} cases")
    logger.info(f"Slope condition holds in {n_sc_holds} cases, violated in {n_sc_viol}")
    logger.info(f"Interval empty given condition holds: {n_empty_given_holds}/{n_sc_holds}")
    logger.info(f"Locally dominated given condition holds: {n_dominated_given_holds}/{n_sc_holds}")

    # ── Plots ────────────────────────────────────────────────────────────────
    plot_kink_grid_results(
        grid_df,
        title="Exp 2: Kink Non-Optimality Grid",
        save_path=str(RESULTS_DIR / "exp2_kink_grid.png"),
    )

    # Objective slice plot for case 1
    fig, ax = plt.subplots(figsize=(8, 5))
    x_kink_val = mkt1.x_kink
    x_range = np.linspace(max(0, x_kink_val - 200), min(budget, x_kink_val + 200), 500)
    y_vals = [mkt1.market_objective(x) for x in x_range]
    ax.plot(x_range, y_vals, linewidth=2, label="f(x)")
    ax.axvline(x_kink_val, color="red", linestyle="--", label=f"x_kink={x_kink_val:.2f}")
    ax.set_xlabel("Allocation x")
    ax.set_ylabel("Market objective f(x)")
    ax.set_title("Exp 2: Market objective around kink (slope condition holds)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.savefig(str(RESULTS_DIR / "exp2_objective_slice.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ── Save results ────────────────────────────────────────────────────────
    summary_df = pd.DataFrame(results)
    summary_df.to_csv(RESULTS_DIR / "exp2_case_summary.csv", index=False)
    grid_df.to_csv(RESULTS_DIR / "exp2_grid_results.csv", index=False)
    logger.info(f"\nResults saved to {RESULTS_DIR}")

    return summary_df, grid_df


if __name__ == "__main__":
    summary_df, grid_df = run_exp2()
    print("\nCase Summary:")
    print(summary_df.to_string(index=False))
    print("\nGrid Sample (first 10 rows):")
    print(grid_df.head(10).to_string(index=False))
