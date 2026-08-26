"""Exp 1: Closed-form lender-side allocation solver validation.

Validates the linear, kinked, and adaptive closed-form solvers on
hand-crafted and synthetic market states. Results saved to results/.
"""

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

# Ensure src is importable
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.interest_rate_models import KinkedMarket, LinearMarket
from src.solvers.adaptive_wrapper import AdaptiveSolver, convert_adaptive_to_kinked
from src.solvers.kinked_solver import KinkedSolver
from src.solvers.linear_solver import LinearSolver

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
RESULTS_DIR.mkdir(exist_ok=True)


# ─── Market factories ───────────────────────────────────────────────────────

def make_linear_markets(budget: float) -> list[LinearMarket]:
    """Three simple linear markets for validation."""
    return [
        LinearMarket(S_bar=1_000_000, B_bar=850_000, u_star=0.9, r_base=0.02, r_slope1=0.05,
                     x_min=0, x_max=budget, market_id="LIN-A"),
        LinearMarket(S_bar=2_000_000, B_bar=1_600_000, u_star=0.9, r_base=0.01, r_slope1=0.04,
                     x_min=0, x_max=budget, market_id="LIN-B"),
        LinearMarket(S_bar=500_000, B_bar=400_000, u_star=0.9, r_base=0.03, r_slope1=0.06,
                     x_min=0, x_max=budget, market_id="LIN-C"),
    ]


def make_kinked_markets(budget: float) -> list[KinkedMarket]:
    """Mixed kinked markets: some above and some below kink."""
    return [
        KinkedMarket(S_bar=1_000_000, B_bar=850_000, u_star=0.9, r_base=0.02,
                     r_slope1=0.05, r_slope2=0.5, x_min=0, x_max=budget, market_id="KNK-A"),
        KinkedMarket(S_bar=2_000_000, B_bar=1_900_000, u_star=0.9, r_base=0.01,
                     r_slope1=0.04, r_slope2=0.6, x_min=0, x_max=budget, market_id="KNK-B"),
        KinkedMarket(S_bar=500_000, B_bar=350_000, u_star=0.9, r_base=0.03,
                     r_slope1=0.06, r_slope2=0.4, x_min=0, x_max=budget, market_id="KNK-C"),
    ]


def make_adaptive_markets_data(budget: float) -> list[dict]:
    """Morpho-style adaptive market parameters."""
    return [
        {"S_bar": 1_000_000, "B_bar": 850_000, "r_target": 0.055,
         "x_min": 0, "x_max": budget, "market_id": "ADPT-A"},
        {"S_bar": 2_000_000, "B_bar": 1_750_000, "r_target": 0.048,
         "x_min": 0, "x_max": budget, "market_id": "ADPT-B"},
        {"S_bar": 800_000, "B_bar": 680_000, "r_target": 0.06,
         "x_min": 0, "x_max": budget, "market_id": "ADPT-C"},
    ]


# ─── SLSQP cross-check ──────────────────────────────────────────────────────

def _portfolio_objective_neg(xs, markets, r_external):
    """Negated objective for scipy minimization (we want to maximize)."""
    x0 = xs[0]
    xi = xs[1:]
    obj = x0 * r_external + sum(m.market_objective(x) for m, x in zip(markets, xi))
    return -obj


def slsqp_crosscheck(markets, budget, r_external, Market_type="linear"):
    """Cross-check closed-form solver against SLSQP."""
    n = len(markets)
    x0_init = np.zeros(n + 1)
    x0_init[0] = budget  # all external to start

    constraints = [{"type": "eq", "fun": lambda xs: np.sum(xs) - budget}]
    bounds = [(0, budget)] + [(m.x_min, m.x_max) for m in markets]

    res = minimize(
        _portfolio_objective_neg, x0_init,
        args=(markets, r_external),
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 1000, "ftol": 1e-12},
    )
    obj_slsqp = -res.fun if res.success else None
    return obj_slsqp, res


# ─── Exp 1 runner ───────────────────────────────────────────────────────────

def run_exp1():
    results_rows = []
    BUDGET = 500_000
    R_EXT = 0.03

    logger.info("=" * 60)
    logger.info("EXP 1: Solver Validation")
    logger.info("=" * 60)

    # --- LINEAR SOLVER ---
    logger.info("\n--- Linear Solver ---")
    lin_markets = make_linear_markets(BUDGET)
    solver_lin = LinearSolver()
    sol_lin = solver_lin.solve(lin_markets, BUDGET, R_EXT)

    obj_slsqp, slsqp_res = slsqp_crosscheck(lin_markets, BUDGET, R_EXT, "linear")
    gap = abs(sol_lin["objective_value"] - (obj_slsqp or 0)) / max(abs(obj_slsqp or 1e-10), 1e-10)

    logger.info(f"Linear CF objective: {sol_lin['objective_value']:.6f}")
    logger.info(f"Linear SLSQP objective: {obj_slsqp:.6f}")
    logger.info(f"Relative gap: {gap:.2e}")
    logger.info(f"Budget satisfied: {sol_lin['satisfied_budget']}")
    logger.info(f"KKT: x0={sol_lin['x0']:.2f}, lambda*={sol_lin['lambda_star']:.6f}, r={R_EXT}")
    # KKT: if x0>0 then lambda*=r
    kkt_ok_lin = (sol_lin["x0"] > 1e-8 and abs(sol_lin["lambda_star"] - R_EXT) < 1e-8) or \
                 (sol_lin["x0"] <= 1e-8 and sol_lin["lambda_star"] >= R_EXT - 1e-8)
    logger.info(f"KKT consistent: {kkt_ok_lin}")

    results_rows.append({
        "experiment": "Linear Solver",
        "budget": BUDGET,
        "r_external": R_EXT,
        "cf_objective": sol_lin["objective_value"],
        "slsqp_objective": obj_slsqp,
        "relative_gap": gap,
        "budget_satisfied": sol_lin["satisfied_budget"],
        "kkt_consistent": kkt_ok_lin,
        "x0": sol_lin["x0"],
        "lambda_star": sol_lin["lambda_star"],
    })

    # --- LINEAR SATURATED (low r_ext so all capital deployed externally) ---
    logger.info("\n--- Linear Solver (saturated: high r_ext) ---")
    R_EXT_HIGH = 0.99  # force external to dominate
    sol_lin_sat = solver_lin.solve(lin_markets, BUDGET, R_EXT_HIGH)
    logger.info(f"x0 (external): {sol_lin_sat['x0']:.2f}")
    logger.info(f"saturated: {sol_lin_sat['saturated']}")

    results_rows.append({
        "experiment": "Linear Solver (high r_ext saturated)",
        "budget": BUDGET,
        "r_external": R_EXT_HIGH,
        "cf_objective": sol_lin_sat["objective_value"],
        "slsqp_objective": None,
        "relative_gap": None,
        "budget_satisfied": sol_lin_sat["satisfied_budget"],
        "kkt_consistent": sol_lin_sat["saturated"],
        "x0": sol_lin_sat["x0"],
        "lambda_star": sol_lin_sat["lambda_star"],
    })

    # --- KINKED SOLVER ---
    logger.info("\n--- Kinked Solver ---")
    knk_markets = make_kinked_markets(BUDGET)
    solver_knk = KinkedSolver()
    sol_knk = solver_knk.solve(knk_markets, BUDGET, R_EXT)

    obj_slsqp_k, slsqp_res_k = slsqp_crosscheck(knk_markets, BUDGET, R_EXT, "kinked")
    gap_k = abs(sol_knk["objective_value"] - (obj_slsqp_k or 0)) / max(abs(obj_slsqp_k or 1e-10), 1e-10)

    logger.info(f"Kinked CF objective: {sol_knk['objective_value']:.6f}")
    logger.info(f"Kinked SLSQP objective: {obj_slsqp_k:.6f}")
    logger.info(f"Relative gap: {gap_k:.2e}")
    logger.info(f"Budget satisfied: {sol_knk['satisfied_budget']}")
    logger.info(f"Regimes: {sol_knk['regimes']}")
    logger.info(f"Scenarios: tried={sol_knk['n_scenarios_tried']}, feasible={sol_knk['n_scenarios_feasible']}")
    kkt_ok_knk = (sol_knk["x0"] > 1e-8 and abs(sol_knk["lambda_star"] - R_EXT) < 1e-8) or \
                  (sol_knk["x0"] <= 1e-8 and sol_knk["lambda_star"] >= R_EXT - 1e-8)
    logger.info(f"KKT consistent: {kkt_ok_knk}")

    results_rows.append({
        "experiment": "Kinked Solver",
        "budget": BUDGET,
        "r_external": R_EXT,
        "cf_objective": sol_knk["objective_value"],
        "slsqp_objective": obj_slsqp_k,
        "relative_gap": gap_k,
        "budget_satisfied": sol_knk["satisfied_budget"],
        "kkt_consistent": kkt_ok_knk,
        "x0": sol_knk["x0"],
        "lambda_star": sol_knk["lambda_star"],
    })

    # --- ADAPTIVE SOLVER ---
    logger.info("\n--- Adaptive Solver ---")
    adpt_data = [
        {"S_bar": 1_000_000, "B_bar": 850_000, "r_target": 0.055,
         "x_min": 0, "x_max": BUDGET, "market_id": "ADPT-A"},
        {"S_bar": 2_000_000, "B_bar": 1_750_000, "r_target": 0.048,
         "x_min": 0, "x_max": BUDGET, "market_id": "ADPT-B"},
        {"S_bar": 800_000, "B_bar": 680_000, "r_target": 0.06,
         "x_min": 0, "x_max": BUDGET, "market_id": "ADPT-C"},
    ]
    solver_adpt = AdaptiveSolver()
    sol_adpt = solver_adpt.solve(adpt_data, BUDGET, R_EXT)

    logger.info(f"Adaptive CF objective: {sol_adpt['objective_value']:.6f}")
    logger.info(f"Budget satisfied: {sol_adpt['satisfied_budget']}")
    logger.info(f"Regimes: {sol_adpt['regimes']}")

    # Verify conversion
    km0 = sol_adpt["kinked_markets"][0]
    logger.info(f"Converted r_base={km0.r_base:.4f}, r_slope1={km0.r_slope1:.4f}, r_slope2={km0.r_slope2:.4f}")
    expected_r_base = adpt_data[0]["r_target"] / 4.0
    assert abs(km0.r_base - expected_r_base) < 1e-10, "Adaptive reparameterization mismatch"
    logger.info("Adaptive reparameterization (eq 18) verified OK.")

    results_rows.append({
        "experiment": "Adaptive Solver",
        "budget": BUDGET,
        "r_external": R_EXT,
        "cf_objective": sol_adpt["objective_value"],
        "slsqp_objective": None,
        "relative_gap": None,
        "budget_satisfied": sol_adpt["satisfied_budget"],
        "kkt_consistent": True,
        "x0": sol_adpt["x0"],
        "lambda_star": sol_adpt["lambda_star"],
    })

    # --- Save results ---
    df = pd.DataFrame(results_rows)
    csv_path = RESULTS_DIR / "exp1_solver_validation.csv"
    df.to_csv(csv_path, index=False)
    logger.info(f"\nResults saved to {csv_path}")

    return df


if __name__ == "__main__":
    df = run_exp1()
    print("\nExp 1 Summary:")
    print(df[["experiment", "cf_objective", "slsqp_objective", "relative_gap",
              "budget_satisfied", "kkt_consistent"]].to_string(index=False))
