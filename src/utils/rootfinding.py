"""Root-finding utilities for the lender-side lambda multiplier solve.

Provides bracketing and Brent's method wrappers for solving
sum_i x_i(lambda) = budget over lambda > r_external.
"""

from typing import Callable
import logging

from scipy.optimize import brentq

logger = logging.getLogger(__name__)


def bracket_lambda(
    allocation_sum_func: Callable[[float], float],
    lam_lower: float,
    budget: float,
    max_iter: int = 100,
    scale_factor: float = 2.0,
) -> tuple[float, float]:
    """Find an upper bracket for lambda such that allocation_sum(lam_upper) <= budget.

    Starts at lam_upper = lam_lower + small_step and doubles until the total
    allocation falls to or below the budget, guaranteeing a bracket for brentq.

    Args:
        allocation_sum_func: Function mapping lambda -> sum_i x_i*(lambda).
        lam_lower: Lower bound for lambda (typically r_external).
        budget: Total budget xi.
        max_iter: Maximum number of doubling iterations.
        scale_factor: Multiplicative step growth per iteration.

    Returns:
        (lam_lower, lam_upper) where allocation_sum(lam_upper) <= budget.

    Raises:
        RuntimeError: If bracket cannot be found within max_iter iterations.
    """
    lam_upper = lam_lower * (1.0 + 1e-4) + 1e-6
    for _ in range(max_iter):
        if allocation_sum_func(lam_upper) <= budget:
            return lam_lower, lam_upper
        lam_upper *= scale_factor
    raise RuntimeError(
        f"Could not bracket lambda in {max_iter} iterations. "
        f"Last lam_upper={lam_upper:.6g}, sum={allocation_sum_func(lam_upper):.6g}, budget={budget:.6g}"
    )


def solve_lambda_brent(
    allocation_sum_func: Callable[[float], float],
    lam_lower: float,
    budget: float,
    tol: float = 1e-14,
    max_iter: int = 200,
) -> float:
    """Solve sum_i x_i*(lambda) = budget for lambda > lam_lower using Brent's method.

    The allocation sum must be monotonically decreasing in lambda, so that
    allocation_sum(lam_lower) > budget and there exists lam_upper with
    allocation_sum(lam_upper) <= budget.

    Args:
        allocation_sum_func: Monotone decreasing function of lambda.
        lam_lower: Lower bound (typically r_external), allocation_sum(lam_lower) > budget.
        budget: Target total allocation.
        tol: Absolute tolerance for Brent's method.
        max_iter: Maximum function evaluations.

    Returns:
        lambda_star such that |allocation_sum(lambda_star) - budget| < tol.

    Raises:
        RuntimeError: If Brent's method fails to converge.
    """
    try:
        lam_lo, lam_hi = bracket_lambda(allocation_sum_func, lam_lower, budget)
    except RuntimeError as e:
        raise RuntimeError(f"Lambda bracketing failed: {e}") from e

    def residual(lam: float) -> float:
        return allocation_sum_func(lam) - budget

    try:
        lam_star = brentq(residual, lam_lo, lam_hi, xtol=tol, maxiter=max_iter)
    except ValueError as e:
        raise RuntimeError(
            f"Brent's method failed: {e}. "
            f"residual({lam_lo:.6g})={residual(lam_lo):.6g}, "
            f"residual({lam_hi:.6g})={residual(lam_hi):.6g}"
        ) from e

    return lam_star


def brent_lambda(
    f: Callable[[float], float],
    lower: float,
    upper: float,
    tol: float = 1e-12,
    max_iter: int = 200,
) -> float:
    """Thin wrapper around scipy.optimize.brentq for direct bracket-based root finding.

    Unlike solve_lambda_brent, this does NOT attempt automatic bracket expansion.
    The caller must supply a valid bracket [lower, upper] where f changes sign.

    Args:
        f: Scalar function of one variable.
        lower: Lower bracket bound.
        upper: Upper bracket bound.
        tol: Absolute tolerance.
        max_iter: Maximum iterations.

    Returns:
        Root r such that f(r) ≈ 0 and lower <= r <= upper.

    Raises:
        ValueError: If f(lower) and f(upper) have the same sign (no bracket).
        RuntimeError: If Brent's method fails to converge.
    """
    fa, fb = f(lower), f(upper)
    if fa * fb > 0:
        raise ValueError(
            f"brent_lambda: no sign change in [{lower:.6g}, {upper:.6g}]; "
            f"f(lower)={fa:.6g}, f(upper)={fb:.6g}"
        )
    try:
        return brentq(f, lower, upper, xtol=tol, maxiter=max_iter)
    except ValueError as e:
        raise RuntimeError(f"brent_lambda failed: {e}") from e
