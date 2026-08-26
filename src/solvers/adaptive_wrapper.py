"""Adaptive-to-kinked static reparameterization for Morpho markets.

Converts Morpho's adaptive interest-rate model (specified by r_t^target)
into a static kinked model using equation (18) from the paper:

    r_base   = r_target / k_d
    r_slope1 = r_target * (1 - 1/k_d)
    r_slope2 = r_target * (k_d - 1)

with hardcoded Morpho constants u* = 0.9 and k_d = 4.
"""

import logging
from typing import Any

from src.models.interest_rate_models import KinkedMarket
from src.solvers.kinked_solver import KinkedSolver

logger = logging.getLogger(__name__)

# Morpho protocol constants (paper Section 5 / equation 18)
MORPHO_U_STAR: float = 0.9
MORPHO_K_D: float = 4.0


def convert_adaptive_to_kinked(
    S_bar: float,
    B_bar: float,
    r_target: float,
    u_star: float = MORPHO_U_STAR,
    k_d: float = MORPHO_K_D,
    x_min: float = 0.0,
    x_max: float | None = None,
    budget: float | None = None,
    market_id: str = "",
) -> KinkedMarket:
    """Convert Morpho adaptive market parameters to a static KinkedMarket.

    Applies equation (18):
        r_base   = r_target / k_d
        r_slope1 = r_target * (1 - 1/k_d)
        r_slope2 = r_target * (k_d - 1)

    Args:
        S_bar: Pre-trade supplied liquidity.
        B_bar: Pre-trade borrowed liquidity.
        r_target: Adaptive model target rate (annualized decimal).
        u_star: Target utilization (default 0.9 per Morpho protocol).
        k_d: Adaptive curve speed parameter (default 4 per Morpho protocol).
        x_min: Minimum allocation (default 0).
        x_max: Maximum allocation. If None, uses budget. Must be provided if budget is None.
        budget: Total budget (used to set x_max if x_max is None).
        market_id: Optional market identifier.

    Returns:
        KinkedMarket with static parameters derived from adaptive model.

    Raises:
        ValueError: If neither x_max nor budget is provided.
    """
    if x_max is None:
        if budget is None:
            raise ValueError("Either x_max or budget must be provided.")
        x_max = budget

    if r_target <= 0:
        raise ValueError(
            f"r_target={r_target:.6g} for market '{market_id}' must be positive. "
            "The adaptive model is undefined for non-positive target rates "
            "(paper notes such cases are atypical with no fallback theory)."
        )

    # Equation (18): adaptive-to-kinked static reparameterization
    r_base = r_target / k_d
    r_slope1 = r_target * (1.0 - 1.0 / k_d)
    r_slope2 = r_target * (k_d - 1.0)

    # Validate utilization is plausible
    u_bar = B_bar / S_bar if S_bar > 0 else 0.0
    if u_bar <= 0.30:
        logger.warning(
            f"Market {market_id}: u_bar={u_bar:.3f} <= 30%. "
            "Paper states such cases are atypical; no fallback theory is provided."
        )

    return KinkedMarket(
        S_bar=S_bar,
        B_bar=B_bar,
        u_star=u_star,
        r_base=r_base,
        r_slope1=r_slope1,
        r_slope2=r_slope2,
        x_min=x_min,
        x_max=x_max,
        market_id=market_id,
    )


class AdaptiveSolver:
    """Lender-side solver for Morpho adaptive-rate markets.

    Converts each market's adaptive parameters to static kinked form,
    then solves with the KinkedSolver.
    """

    def __init__(
        self,
        u_star: float = MORPHO_U_STAR,
        k_d: float = MORPHO_K_D,
        budget_tol: float = 1e-8,
    ) -> None:
        """Initialize the adaptive solver.

        Args:
            u_star: Target utilization (Morpho constant = 0.9).
            k_d: Adaptive curve speed (Morpho constant = 4).
            budget_tol: Budget constraint tolerance.
        """
        self.u_star = u_star
        self.k_d = k_d
        self._kinked_solver = KinkedSolver(budget_tol=budget_tol)

    def solve(
        self,
        markets_data: list[dict[str, Any]],
        budget: float,
        r_external: float,
    ) -> dict[str, Any]:
        """Solve the allocation problem for a list of Morpho adaptive markets.

        Args:
            markets_data: List of dicts, each with:
                - S_bar: supplied liquidity
                - B_bar: borrowed liquidity
                - r_target: adaptive target rate
                - x_min (optional, default 0)
                - x_max (optional, default budget)
                - market_id (optional)
            budget: Total capital to allocate.
            r_external: Fixed external yield rate.

        Returns:
            Solution dict from KinkedSolver plus 'kinked_markets' list.
        """
        kinked_markets = []
        for md in markets_data:
            km = convert_adaptive_to_kinked(
                S_bar=float(md["S_bar"]),
                B_bar=float(md["B_bar"]),
                r_target=float(md["r_target"]),
                u_star=self.u_star,
                k_d=self.k_d,
                x_min=float(md.get("x_min", 0.0)),
                x_max=float(md.get("x_max", budget)),
                budget=budget,
                market_id=str(md.get("market_id", "")),
            )
            kinked_markets.append(km)

        result = self._kinked_solver.solve(kinked_markets, budget, r_external)
        result["kinked_markets"] = kinked_markets
        return result
