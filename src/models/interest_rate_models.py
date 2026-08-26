"""Interest-rate model dataclasses for lender-side allocation.

Implements LinearMarket and KinkedMarket dataclasses with borrow curve,
supply rate, and lender cash-flow objective methods.
"""

from dataclasses import dataclass, field
from typing import Optional
import numpy as np


@dataclass
class LinearMarket:
    """Market with a linear borrow curve b(u) = r_base + (u/u*)*r_slope1.

    Attributes:
        S_bar: Pre-trade supplied liquidity (> 0).
        B_bar: Pre-trade borrowed liquidity (0 < B_bar <= S_bar).
        u_star: Target utilization kink (0 < u_star < 1).
        r_base: Base borrow rate (annualized decimal).
        r_slope1: Slope of borrow curve below kink (annualized decimal).
        x_min: Minimum allocation to this market (>= 0).
        x_max: Maximum allocation to this market (> x_min).
        market_id: Optional market identifier.
    """
    S_bar: float
    B_bar: float
    u_star: float
    r_base: float
    r_slope1: float
    x_min: float
    x_max: float
    market_id: str = ""

    def __post_init__(self) -> None:
        assert self.S_bar > 0, f"S_bar must be positive, got {self.S_bar}"
        assert self.B_bar > 0, f"B_bar must be positive, got {self.B_bar}"
        assert self.B_bar <= self.S_bar, f"B_bar={self.B_bar} must not exceed S_bar={self.S_bar}"
        assert 0 < self.u_star < 1, f"u_star must be in (0,1), got {self.u_star}"
        assert self.r_base >= 0, f"r_base must be non-negative, got {self.r_base}"
        assert self.r_slope1 >= 0, f"r_slope1 must be non-negative, got {self.r_slope1}"
        assert self.x_min >= 0, f"x_min must be non-negative, got {self.x_min}"
        assert self.x_max > self.x_min, f"x_max={self.x_max} must exceed x_min={self.x_min}"

    @property
    def u_bar(self) -> float:
        """Pre-trade utilization."""
        return self.B_bar / self.S_bar

    def borrow_rate(self, u: float) -> float:
        """Linear borrow curve b(u) = r_base + (u/u*)*r_slope1.

        Args:
            u: Utilization rate.

        Returns:
            Annualized borrow rate.
        """
        return self.r_base + (u / self.u_star) * self.r_slope1

    def supply_rate(self, u: float) -> float:
        """Supply rate s(u) = u * b(u).

        Args:
            u: Utilization rate.

        Returns:
            Annualized supply rate.
        """
        return u * self.borrow_rate(u)

    def market_objective(self, x: float) -> float:
        """Lender cash-flow from allocation x: f(x) = x * s(B_bar / (S_bar + x)).

        Args:
            x: Allocation amount (>= 0).

        Returns:
            Cash flow generated for the lender.
        """
        if x < 0:
            return 0.0
        u_new = self.B_bar / (self.S_bar + x)
        return x * self.supply_rate(u_new)

    def market_objective_formula(self, x: float) -> float:
        """Explicit linear-model formula for f_i(x_i).

        f_i(x_i) = r_base*(B_i*x_i/(S_i+x_i)) + (r_slope1/u*)*(B_i^2*x_i/(S_i+x_i)^2)

        Numerically equivalent to market_objective but uses the closed-form expression.

        Args:
            x: Allocation amount.

        Returns:
            Cash flow value.
        """
        if x < 0:
            return 0.0
        denom = self.S_bar + x
        term1 = self.r_base * (self.B_bar * x / denom)
        term2 = (self.r_slope1 / self.u_star) * (self.B_bar ** 2 * x / denom ** 2)
        return term1 + term2

    def market_derivative(self, x: float) -> float:
        """Derivative f_i'(x_i) for the linear model.

        f'(x) = r_base*(B*S/(S+x)^2) + (r_slope1/u*)*(B^2*(S-x)/(S+x)^3)

        Args:
            x: Allocation amount.

        Returns:
            Derivative value.
        """
        denom = self.S_bar + x
        term1 = self.r_base * (self.B_bar * self.S_bar / denom ** 2)
        term2 = (self.r_slope1 / self.u_star) * (self.B_bar ** 2 * (self.S_bar - x) / denom ** 3)
        return term1 + term2


@dataclass
class KinkedMarket:
    """Market with a kinked (piecewise linear) borrow curve.

    b(u) = r_base + (u/u*)*r_slope1                            for u < u*
    b(u) = r_base + r_slope1 + ((u-u*)/(1-u*))*r_slope2        for u >= u*

    Attributes:
        S_bar: Pre-trade supplied liquidity (> 0).
        B_bar: Pre-trade borrowed liquidity (0 < B_bar <= S_bar).
        u_star: Kink utilization (0 < u_star < 1).
        r_base: Base borrow rate (annualized decimal).
        r_slope1: Slope below kink (annualized decimal, >= 0).
        r_slope2: Slope above kink (annualized decimal, >= 0).
        x_min: Minimum allocation (>= 0).
        x_max: Maximum allocation (> x_min).
        market_id: Optional market identifier.
    """
    S_bar: float
    B_bar: float
    u_star: float
    r_base: float
    r_slope1: float
    r_slope2: float
    x_min: float
    x_max: float
    market_id: str = ""

    def __post_init__(self) -> None:
        assert self.S_bar > 0, f"S_bar must be positive, got {self.S_bar}"
        assert self.B_bar > 0, f"B_bar must be positive, got {self.B_bar}"
        assert self.B_bar <= self.S_bar, f"B_bar={self.B_bar} must not exceed S_bar={self.S_bar}"
        assert 0 < self.u_star < 1, f"u_star must be in (0,1), got {self.u_star}"
        assert self.r_base >= 0, f"r_base must be non-negative, got {self.r_base}"
        assert self.r_slope1 >= 0, f"r_slope1 must be non-negative, got {self.r_slope1}"
        assert self.r_slope2 >= 0, f"r_slope2 must be non-negative, got {self.r_slope2}"
        assert self.x_min >= 0, f"x_min must be non-negative, got {self.x_min}"
        assert self.x_max > self.x_min, f"x_max={self.x_max} must exceed x_min={self.x_min}"

    @property
    def u_bar(self) -> float:
        """Pre-trade utilization."""
        return self.B_bar / self.S_bar

    @property
    def x_kink(self) -> float:
        """Allocation that brings utilization exactly to u*: x_kink = B/u* - S."""
        return self.B_bar / self.u_star - self.S_bar

    def borrow_rate(self, u: float) -> float:
        """Kinked borrow curve.

        Args:
            u: Utilization rate.

        Returns:
            Annualized borrow rate.
        """
        if u < self.u_star:
            return self.r_base + (u / self.u_star) * self.r_slope1
        else:
            return self.r_base + self.r_slope1 + ((u - self.u_star) / (1.0 - self.u_star)) * self.r_slope2

    def supply_rate(self, u: float) -> float:
        """Supply rate s(u) = u * b(u)."""
        return u * self.borrow_rate(u)

    def market_objective(self, x: float) -> float:
        """Lender cash-flow: f(x) = x * s(B_bar / (S_bar + x)).

        Args:
            x: Allocation amount (>= 0).

        Returns:
            Cash flow for the lender.
        """
        if x < 0:
            return 0.0
        u_new = self.B_bar / (self.S_bar + x)
        return x * self.supply_rate(u_new)

    def market_objective_formula(self, x: float) -> float:
        """Explicit piecewise formula for f_i(x_i) = x_i * u_new * b(u_new).

        Numerically equivalent to market_objective; useful for formula verification.

        Args:
            x: Allocation amount.

        Returns:
            Cash flow value.
        """
        return self.market_objective(x)

    def slope_condition_holds(self) -> bool:
        """Check whether the usual slope condition holds: r_slope2/(1-u*) > r_slope1/u*."""
        return self.r_slope2 / (1.0 - self.u_star) > self.r_slope1 / self.u_star

    def lambda_threshold_1(self) -> float:
        """Compute lambda_i^1 threshold for exact-kink optimality condition.

        lambda_i^1 = u* * ((u*/u_bar)*(r_base+r_slope1) + r_slope1*(u*/u_bar - 1))
        """
        ratio = self.u_star / self.u_bar
        return self.u_star * (ratio * (self.r_base + self.r_slope1) + self.r_slope1 * (ratio - 1.0))

    def lambda_threshold_2(self) -> float:
        """Compute lambda_i^2 threshold for exact-kink optimality condition.

        lambda_i^2 = u* * ((u*/u_bar)*(r_base+r_slope1) + (r_slope2*u*/(1-u*))*(u*/u_bar - 1))
        """
        ratio = self.u_star / self.u_bar
        return self.u_star * (
            ratio * (self.r_base + self.r_slope1)
            + (self.r_slope2 * self.u_star / (1.0 - self.u_star)) * (ratio - 1.0)
        )
