"""Linear-model closed-form lender-side allocation solver.

Implements the Cardano-based closed-form solution for the lender-side
capital allocation problem under a linear interest-rate model.

Optimization problem:
    max  x_0*r + sum_i f_i(x_i)
    s.t. x_0 + sum_i x_i = xi
         x_0 >= 0
         x_min_i <= x_i <= x_max_i

where f_i(x_i) = r_base*(B_i*x_i/(S_i+x_i)) + (r_slope1/u*)*(B_i^2*x_i/(S_i+x_i)^2).
"""

import logging
from typing import Any

import numpy as np

from src.models.interest_rate_models import LinearMarket
from src.utils.cardano import cardano_real_root
from src.utils.rootfinding import solve_lambda_brent

logger = logging.getLogger(__name__)


def _cardano_candidate_linear(
    market: LinearMarket,
    lam: float,
) -> float:
    """Compute unconstrained Cardano candidate x_i*(lambda) for linear model.

    Solves g_i'(x_i, lambda) = f_i'(x_i) - lambda = 0 via Cardano's formula.

    p_i^1 = (B*S/lam)*(r_slope1*u_bar/u* - r_base)
    q_i^1 = -2*r_slope1*B^2*S/(lam*u*)

    The stationary point satisfies t^3 + p*t + q = 0 where t = S + x.
    Returns kappa(p,q) - S, clipped to [x_min, x_max].

    Args:
        market: LinearMarket instance.
        lam: Lagrange multiplier (> 0).

    Returns:
        Optimal allocation for this market given lam, clipped to bounds.
    """
    B = market.B_bar
    S = market.S_bar
    u_bar = market.u_bar
    u_star = market.u_star
    r_base = market.r_base
    r_slope1 = market.r_slope1

    p = (B * S / lam) * (r_slope1 * u_bar / u_star - r_base)
    q = -2.0 * r_slope1 * B ** 2 * S / (lam * u_star)

    t_star = cardano_real_root(p, q)
    x_star = t_star - S

    return float(np.clip(x_star, market.x_min, market.x_max))


def _total_allocation_linear(markets: list[LinearMarket], lam: float) -> float:
    """Sum of Cardano candidates across all markets for given lambda.

    Args:
        markets: List of LinearMarket instances.
        lam: Lagrange multiplier.

    Returns:
        Total allocation sum_i x_i*(lam).
    """
    return sum(_cardano_candidate_linear(m, lam) for m in markets)


class LinearSolver:
    """Closed-form lender-side allocation solver for linear interest-rate models.

    Implements the two-phase solution:
    1. Saturated test: if sum x_i*(r) <= budget, set lambda*=r, x0=budget-sum.
    2. Unsaturated: find lambda* > r via Brent's method.
    """

    def __init__(self, budget_tol: float = 1e-8) -> None:
        """Initialize the solver.

        Args:
            budget_tol: Relative tolerance for budget constraint validation.
        """
        self.budget_tol = budget_tol

    def _cardano_candidate(self, market: LinearMarket, lam: float) -> float:
        """Instance-method wrapper for the module-level Cardano candidate.

        Delegates to :func:`_cardano_candidate_linear`.

        Args:
            market: LinearMarket instance.
            lam: Lagrange multiplier (> 0).

        Returns:
            Optimal allocation clipped to market bounds.
        """
        return _cardano_candidate_linear(market, lam)

    def solve(
        self,
        markets: list[LinearMarket],
        budget: float,
        r_external: float,
    ) -> dict[str, Any]:
        """Solve the lender-side allocation problem for linear markets.

        Args:
            markets: List of LinearMarket instances (n markets).
            budget: Total capital to allocate (xi > 0).
            r_external: Fixed external yield rate (r >= 0).

        Returns:
            Dictionary with keys:
                allocations: list of per-market allocations [x_1, ..., x_n]
                x0: external allocation
                lambda_star: optimal Lagrange multiplier
                total_allocation: sum of all allocations (should equal budget)
                objective_value: achieved objective value
                satisfied_budget: whether budget constraint is met within tolerance
                saturated: whether external allocation is positive (lambda* = r)
        """
        assert budget > 0, f"Budget must be positive, got {budget}"
        assert r_external >= 0, f"External rate must be non-negative, got {r_external}"
        assert len(markets) > 0, "At least one market required"

        lam_r = max(r_external, 1e-10)

        # Phase 1: Test saturated case (lambda* = r)
        total_at_r = _total_allocation_linear(markets, lam_r)

        if total_at_r <= budget + self.budget_tol * budget:
            # Saturated: some budget flows to external yield
            lambda_star = r_external
            allocations = [_cardano_candidate_linear(m, lam_r) for m in markets]
            x0 = budget - sum(allocations)
            x0 = max(x0, 0.0)
            saturated = True
        else:
            # Unsaturated: all budget deployed in markets, find lambda* > r
            x0 = 0.0
            saturated = False
            try:
                lambda_star = solve_lambda_brent(
                    lambda lam: _total_allocation_linear(markets, lam),
                    lam_r,
                    budget,
                )
                allocations = [_cardano_candidate_linear(m, lambda_star) for m in markets]
            except RuntimeError as e:
                logger.warning(f"Linear solver Brent failed: {e}. Falling back to r-level solution.")
                lambda_star = r_external
                allocations = [_cardano_candidate_linear(m, lam_r) for m in markets]
                x0 = max(budget - sum(allocations), 0.0)
                saturated = True

        total_alloc = sum(allocations) + x0
        objective = x0 * r_external + sum(
            m.market_objective(x) for m, x in zip(markets, allocations)
        )

        budget_residual = abs(total_alloc - budget) / (budget + 1e-15)
        satisfied = budget_residual < self.budget_tol

        if not satisfied:
            logger.warning(
                f"Budget constraint not satisfied: residual={budget_residual:.2e}, "
                f"total={total_alloc:.6g}, budget={budget:.6g}"
            )

        return {
            "allocations": allocations,
            "x0": x0,
            "lambda_star": lambda_star,
            "total_allocation": total_alloc,
            "objective_value": objective,
            "satisfied_budget": satisfied,
            "saturated": saturated,
            "budget_residual": budget_residual,
        }
