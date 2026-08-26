"""Kinked-model piecewise lender-side allocation solver.

Implements regime enumeration over pre-kink (branch 1) and post-kink (branch 2)
intervals for each market, then solves branch-restricted subproblems and selects
the best feasible scenario by objective value.

The kinked borrow curve is:
    b(u) = r_base + (u/u*)*r_slope1              for u < u*
    b(u) = r_base + r_slope1 + ((u-u*)/(1-u*))*r_slope2  for u >= u*
"""

import logging
from itertools import product
from typing import Any, Optional

import numpy as np

from src.models.interest_rate_models import KinkedMarket
from src.utils.cardano import cardano_real_root
from src.utils.rootfinding import solve_lambda_brent

logger = logging.getLogger(__name__)


def _cardano_candidate_pre_kink(market: KinkedMarket, lam: float) -> float:
    """Unconstrained Cardano candidate for pre-kink branch (regime 1).

    Uses coefficients:
        p_i^1 = (B*S/lam)*(r_slope1*u_bar/u* - r_base)
        q_i^1 = -2*r_slope1*B^2*S/(lam*u*)

    Args:
        market: KinkedMarket instance.
        lam: Lagrange multiplier (> 0).

    Returns:
        Raw (unconstrained) candidate x for pre-kink branch.
    """
    B = market.B_bar
    S = market.S_bar
    u_bar = market.u_bar
    u_star = market.u_star

    p = (B * S / lam) * (market.r_slope1 * u_bar / u_star - market.r_base)
    q = -2.0 * market.r_slope1 * B ** 2 * S / (lam * u_star)
    t_star = cardano_real_root(p, q)
    return t_star - S


def _cardano_candidate_post_kink(market: KinkedMarket, lam: float) -> float:
    """Unconstrained Cardano candidate for post-kink branch (regime 2).

    Uses coefficients:
        p_i^2 = (B*S/lam)*(r_slope2*(u_bar+u*)/(1-u*) - r_base - r_slope1)
        q_i^2 = -2*r_slope2*B^2*S/(lam*(1-u*))

    Args:
        market: KinkedMarket instance.
        lam: Lagrange multiplier (> 0).

    Returns:
        Raw (unconstrained) candidate x for post-kink branch.
    """
    B = market.B_bar
    S = market.S_bar
    u_bar = market.u_bar
    u_star = market.u_star
    one_minus = 1.0 - u_star

    p = (B * S / lam) * (market.r_slope2 * (u_bar + u_star) / one_minus - market.r_base - market.r_slope1)
    q = -2.0 * market.r_slope2 * B ** 2 * S / (lam * one_minus)
    t_star = cardano_real_root(p, q)
    return t_star - S


def _branch_clip(x: float, lo: float, hi: float) -> float:
    """Clip x to [lo, hi], clamping to lo if lo > hi."""
    if lo > hi:
        return lo
    return float(np.clip(x, lo, hi))


def _regime_candidate(market: KinkedMarket, regime: int, lam: float) -> float:
    """Compute branch-restricted Cardano candidate for market under given regime.

    Regime 1 (pre-kink branch): valid for x >= x_kink (u <= u*).
        Clips to [max(x_min, x_kink), x_max].
        For below-kink markets (x_kink <= x_min), clips to [x_min, x_max].

    Regime 2 (post-kink branch): valid for x < x_kink (u > u*).
        Clips to [x_min, min(x_max, x_kink)].

    Args:
        market: KinkedMarket instance.
        regime: Branch index (1 or 2).
        lam: Lagrange multiplier.

    Returns:
        Branch-feasible allocation candidate.
    """
    x_kink = market.x_kink

    if regime == 1:
        # Pre-kink formula valid where u <= u* => x >= x_kink
        x_raw = _cardano_candidate_pre_kink(market, lam)
        lo = max(market.x_min, x_kink)
        hi = market.x_max
        return _branch_clip(x_raw, lo, hi)
    else:  # regime == 2
        # Post-kink formula valid where u > u* => x < x_kink
        x_raw = _cardano_candidate_post_kink(market, lam)
        lo = market.x_min
        hi = min(market.x_max, x_kink)
        return _branch_clip(x_raw, lo, hi)


def _admissible_regimes(market: KinkedMarket, budget: float, r_external: float) -> list[int]:
    """Compute the set of admissible regimes M_i for a market.

    Rules (paper methodology):
    - {1}       if u_bar_i < u*
    - {1, 2}    if u_bar_i >= u* AND x_kink <= budget AND lam_i^1 >= r_external
    - {2}       otherwise (when u_bar_i >= u*)

    Args:
        market: KinkedMarket instance.
        budget: Total budget xi.
        r_external: External yield r.

    Returns:
        List of admissible regime indices (subset of {1, 2}).
    """
    if market.u_bar < market.u_star:
        return [1]

    x_kink = market.x_kink
    lam_i1 = market.lambda_threshold_1()

    if x_kink <= budget and lam_i1 >= r_external:
        return [1, 2]
    else:
        return [2]


def _total_allocation_scenario(
    markets: list[KinkedMarket],
    regimes: tuple[int, ...],
    lam: float,
) -> float:
    """Sum of branch-restricted candidates for a given scenario and lambda.

    Args:
        markets: List of KinkedMarket instances.
        regimes: Tuple of regime indices (one per market).
        lam: Lagrange multiplier.

    Returns:
        Total allocation sum_i x_i*(lam, regime_i).
    """
    return sum(_regime_candidate(m, r, lam) for m, r in zip(markets, regimes))


def _solve_scenario(
    markets: list[KinkedMarket],
    regimes: tuple[int, ...],
    budget: float,
    r_external: float,
    budget_tol: float = 1e-8,
) -> Optional[dict[str, Any]]:
    """Solve the portfolio problem for a specific regime scenario.

    Applies the same two-phase logic as the linear solver:
    Phase 1: Test lambda = r (saturated).
    Phase 2: Brent root-find for lambda > r (unsaturated).

    Args:
        markets: List of KinkedMarket instances.
        regimes: Regime tuple for this scenario.
        budget: Total budget.
        r_external: External yield rate.
        budget_tol: Relative budget tolerance.

    Returns:
        Solution dict or None if scenario is infeasible.
    """
    lam_r = max(r_external, 1e-10)

    total_at_r = _total_allocation_scenario(markets, regimes, lam_r)

    if total_at_r <= budget + budget_tol * budget:
        lambda_star = r_external
        allocations = [_regime_candidate(m, reg, lam_r) for m, reg in zip(markets, regimes)]
        x0 = max(budget - sum(allocations), 0.0)
        saturated = True
    else:
        x0 = 0.0
        saturated = False
        try:
            lambda_star = solve_lambda_brent(
                lambda lam: _total_allocation_scenario(markets, regimes, lam),
                lam_r,
                budget,
            )
            allocations = [_regime_candidate(m, reg, lambda_star) for m, reg in zip(markets, regimes)]
        except RuntimeError as e:
            logger.debug(f"Brent failed for regime {regimes}: {e}")
            return None

    # Validate branch consistency.
    # Regime 1 (pre-kink): x should be >= x_kink (only relevant for above-kink markets).
    # Regime 2 (post-kink): x should be <= x_kink.
    tol = 1e-8 * max(1.0, budget)
    for m, x, reg in zip(markets, allocations, regimes):
        x_kink = m.x_kink
        if reg == 1 and x_kink > m.x_min and x < x_kink - tol:
            return None
        if reg == 2 and x > x_kink + tol:
            return None

    total_alloc = sum(allocations) + x0
    objective = x0 * r_external + sum(
        m.market_objective(x) for m, x in zip(markets, allocations)
    )

    return {
        "allocations": allocations,
        "x0": x0,
        "lambda_star": lambda_star,
        "total_allocation": total_alloc,
        "objective_value": objective,
        "saturated": saturated,
        "regimes": list(regimes),
    }


class KinkedSolver:
    """Regime-enumeration lender-side allocation solver for kinked interest-rate models.

    Enumerates all admissible regime combinations, solves each as a branch-restricted
    portfolio problem, and returns the globally best feasible scenario.
    """

    def __init__(self, budget_tol: float = 1e-8) -> None:
        """Initialize the solver.

        Args:
            budget_tol: Relative tolerance for budget constraint validation.
        """
        self.budget_tol = budget_tol

    def compute_admissible_regimes(
        self,
        market: KinkedMarket,
        budget: float,
        r_external: float = 0.0,
    ) -> set[int]:
        """Return the admissible regime set for a single market as a Python set.

        Delegates to the module-level :func:`_admissible_regimes` function and
        converts the result to a set for convenient membership testing in tests.

        Args:
            market: KinkedMarket instance.
            budget: Total budget xi.
            r_external: External yield rate r (default 0).

        Returns:
            Set of admissible regime indices, e.g. {1} or {1, 2} or {2}.
        """
        return set(_admissible_regimes(market, budget, r_external))

    def solve(
        self,
        markets: list[KinkedMarket],
        budget: float,
        r_external: float,
    ) -> dict[str, Any]:
        """Solve the lender-side allocation problem for kinked markets.

        Args:
            markets: List of KinkedMarket instances.
            budget: Total capital to allocate (xi > 0).
            r_external: Fixed external yield rate (r >= 0).

        Returns:
            Dictionary with:
                allocations: per-market allocations [x_1, ..., x_n]
                x0: external allocation
                lambda_star: optimal Lagrange multiplier
                total_allocation: sum of all allocations
                objective_value: achieved objective
                satisfied_budget: budget constraint check
                saturated: True if x0 > 0 (lambda* = r)
                regimes: list of optimal branch indices
                n_scenarios_tried: number of regime scenarios evaluated
                n_scenarios_feasible: number of feasible scenarios found
        """
        assert budget > 0, f"Budget must be positive, got {budget}"
        assert r_external >= 0, f"External rate must be non-negative, got {r_external}"
        assert len(markets) > 0, "At least one market required"

        # Build admissible regime sets
        regime_sets = [_admissible_regimes(m, budget, r_external) for m in markets]
        logger.debug(f"Regime sets: {regime_sets}")

        # Enumerate all regime combinations
        all_scenarios = list(product(*regime_sets))
        logger.debug(f"Total scenarios before filtering: {len(all_scenarios)}")

        # Filter: discard scenarios where above-kink markets on pre-kink branch exceed budget
        feasible_scenarios = []
        for scenario in all_scenarios:
            pre_kink_kink_sum = sum(
                markets[i].x_kink
                for i, reg in enumerate(scenario)
                if reg == 1 and markets[i].u_bar >= markets[i].u_star
            )
            if pre_kink_kink_sum <= budget:
                feasible_scenarios.append(scenario)

        logger.debug(f"Scenarios after kink-sum filter: {len(feasible_scenarios)}")

        best_solution = None
        best_objective = -np.inf
        n_feasible = 0

        for scenario in feasible_scenarios:
            sol = _solve_scenario(markets, scenario, budget, r_external, self.budget_tol)
            if sol is not None:
                n_feasible += 1
                if sol["objective_value"] > best_objective:
                    best_objective = sol["objective_value"]
                    best_solution = sol

        if best_solution is None:
            logger.warning("No feasible scenario found; falling back to unconstrained branch=1 everywhere.")
            default_regimes = tuple(1 for _ in markets)
            best_solution = _solve_scenario(markets, default_regimes, budget, r_external, self.budget_tol)
            if best_solution is None:
                # Emergency: allocate everything externally
                best_solution = {
                    "allocations": [m.x_min for m in markets],
                    "x0": budget - sum(m.x_min for m in markets),
                    "lambda_star": r_external,
                    "total_allocation": budget,
                    "objective_value": (budget - sum(m.x_min for m in markets)) * r_external,
                    "saturated": True,
                    "regimes": [1] * len(markets),
                }

        allocations = best_solution["allocations"]
        x0 = best_solution["x0"]
        total_alloc = sum(allocations) + x0
        budget_residual = abs(total_alloc - budget) / (budget + 1e-15)
        satisfied = budget_residual < self.budget_tol

        return {
            "allocations": allocations,
            "x0": x0,
            "lambda_star": best_solution["lambda_star"],
            "total_allocation": total_alloc,
            "objective_value": best_solution["objective_value"],
            "satisfied_budget": satisfied,
            "saturated": best_solution["saturated"],
            "regimes": best_solution["regimes"],
            "budget_residual": budget_residual,
            "n_scenarios_tried": len(feasible_scenarios),
            "n_scenarios_feasible": n_feasible,
        }
