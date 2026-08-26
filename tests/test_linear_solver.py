"""Tests for the linear closed-form lender-side allocation solver.

Tests cover: saturated case, unsaturated case, budget constraint, KKT conditions,
edge cases, and numerical consistency with the explicit formula.
"""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.interest_rate_models import LinearMarket
from src.solvers.linear_solver import LinearSolver


# ── Helpers ──────────────────────────────────────────────────────────────────

def make_market(S=1_000_000, B=850_000, u_star=0.9, r_base=0.02, r_slope1=0.05, budget=500_000):
    return LinearMarket(S_bar=S, B_bar=B, u_star=u_star, r_base=r_base,
                        r_slope1=r_slope1, x_min=0.0, x_max=budget, market_id="TEST")


def make_three_markets(budget):
    return [
        LinearMarket(S_bar=1_000_000, B_bar=850_000, u_star=0.9, r_base=0.02,
                     r_slope1=0.05, x_min=0, x_max=budget),
        LinearMarket(S_bar=2_000_000, B_bar=1_600_000, u_star=0.9, r_base=0.01,
                     r_slope1=0.04, x_min=0, x_max=budget),
        LinearMarket(S_bar=500_000, B_bar=400_000, u_star=0.9, r_base=0.03,
                     r_slope1=0.06, x_min=0, x_max=budget),
    ]


# ── Market model tests ───────────────────────────────────────────────────────

class TestLinearMarket:
    def test_u_bar(self):
        m = make_market(S=1000, B=900)
        assert abs(m.u_bar - 0.9) < 1e-12

    def test_borrow_rate_at_ustar(self):
        """b(u*) = r_base + r_slope1."""
        m = make_market(r_base=0.02, r_slope1=0.05)
        b_at_ustar = m.borrow_rate(m.u_star)
        assert abs(b_at_ustar - (0.02 + 0.05)) < 1e-12

    def test_borrow_rate_at_zero(self):
        """b(0) = r_base."""
        m = make_market(r_base=0.02, r_slope1=0.05)
        assert abs(m.borrow_rate(0.0) - 0.02) < 1e-12

    def test_supply_rate_is_u_times_borrow(self):
        m = make_market()
        u = 0.8
        assert abs(m.supply_rate(u) - u * m.borrow_rate(u)) < 1e-12

    def test_market_objective_at_zero(self):
        """Allocating 0 should give 0 cash flow."""
        m = make_market()
        assert m.market_objective(0.0) == 0.0

    def test_market_objective_positive(self):
        m = make_market()
        assert m.market_objective(10_000) > 0

    def test_formula_vs_explicit(self):
        """market_objective and market_objective_formula must agree."""
        m = make_market()
        for x in [0, 100, 10_000, 200_000, 499_999]:
            v1 = m.market_objective(x)
            v2 = m.market_objective_formula(x)
            assert abs(v1 - v2) < 1e-8 * max(abs(v1), 1), f"Mismatch at x={x}: {v1} vs {v2}"

    def test_derivative_valid(self):
        """Derivative should be positive and decreasing."""
        m = make_market()
        d1 = m.market_derivative(0)
        d2 = m.market_derivative(100_000)
        assert d1 > 0
        assert d1 > d2  # decreasing in x

    def test_invalid_B_bar(self):
        with pytest.raises(AssertionError):
            LinearMarket(S_bar=1000, B_bar=1100, u_star=0.9, r_base=0.0,
                         r_slope1=0.05, x_min=0, x_max=2000)

    def test_invalid_ustar(self):
        with pytest.raises(AssertionError):
            LinearMarket(S_bar=1000, B_bar=800, u_star=1.5, r_base=0.0,
                         r_slope1=0.05, x_min=0, x_max=2000)


# ── Solver tests ─────────────────────────────────────────────────────────────

class TestLinearSolver:
    def setup_method(self):
        self.solver = LinearSolver()

    def test_budget_constraint_satisfied(self):
        """Total allocation must exactly equal budget."""
        markets = make_three_markets(500_000)
        sol = self.solver.solve(markets, 500_000, 0.03)
        assert sol["satisfied_budget"], f"Budget residual: {sol['budget_residual']:.2e}"
        total = sol["total_allocation"]
        assert abs(total - 500_000) < 1e-3, f"Total={total}, budget=500000"

    def test_allocations_nonnegative(self):
        markets = make_three_markets(500_000)
        sol = self.solver.solve(markets, 500_000, 0.03)
        assert all(x >= -1e-10 for x in sol["allocations"])
        assert sol["x0"] >= -1e-10

    def test_allocations_within_bounds(self):
        markets = make_three_markets(500_000)
        sol = self.solver.solve(markets, 500_000, 0.03)
        for m, x in zip(markets, sol["allocations"]):
            assert x >= m.x_min - 1e-8, f"x={x} < x_min={m.x_min}"
            assert x <= m.x_max + 1e-8, f"x={x} > x_max={m.x_max}"

    def test_kkt_x0_positive_implies_lambda_eq_r(self):
        """If x0 > 0 then lambda* = r (KKT complementary slackness)."""
        markets = make_three_markets(1_000_000)
        r = 0.99  # very high r forces external allocation
        sol = self.solver.solve(markets, 1_000_000, r)
        if sol["x0"] > 1e-6:
            assert abs(sol["lambda_star"] - r) < 1e-8, \
                f"KKT violated: x0={sol['x0']:.2f}, lambda*={sol['lambda_star']:.6f}, r={r}"

    def test_kkt_lambda_above_r_implies_x0_zero(self):
        """If lambda* > r then x0 = 0."""
        markets = make_three_markets(500_000)
        r = 0.001
        sol = self.solver.solve(markets, 500_000, r)
        if sol["lambda_star"] > r + 1e-8:
            assert sol["x0"] <= 1e-6, f"x0={sol['x0']:.4f} > 0 but lambda* > r"

    def test_saturated_high_r(self):
        """With very high external rate, all funds should go to external yield."""
        markets = make_three_markets(100_000)
        sol = self.solver.solve(markets, 100_000, r_external=100.0)
        assert sol["saturated"], "Expected saturated (x0 > 0) with very high r"
        assert sol["x0"] > 0, f"Expected x0 > 0 with r=100, got x0={sol['x0']}"

    def test_unsaturated_all_to_markets(self):
        """With r=0 and large market capacities, all capital should go to markets."""
        markets = make_three_markets(100_000)
        sol = self.solver.solve(markets, 100_000, r_external=0.0)
        assert sol["x0"] < 1.0, f"Expected x0~0 with r=0, got x0={sol['x0']:.2f}"

    def test_objective_positive(self):
        markets = make_three_markets(200_000)
        sol = self.solver.solve(markets, 200_000, 0.02)
        assert sol["objective_value"] > 0

    def test_single_market(self):
        """Single market case should still satisfy all constraints."""
        markets = [make_market(budget=50_000)]
        sol = self.solver.solve(markets, 50_000, 0.01)
        assert sol["satisfied_budget"]
        assert abs(sol["total_allocation"] - 50_000) < 1e-4

    def test_objective_consistency_with_formula(self):
        """Objective should match direct evaluation of market objectives."""
        markets = make_three_markets(300_000)
        sol = self.solver.solve(markets, 300_000, 0.02)
        direct_obj = sol["x0"] * 0.02 + sum(
            m.market_objective(x) for m, x in zip(markets, sol["allocations"])
        )
        assert abs(sol["objective_value"] - direct_obj) < 1e-6

    def test_solver_dominates_equal_split(self):
        """Solver should find at least as good a solution as equal allocation."""
        markets = make_three_markets(300_000)
        r = 0.02
        sol = self.solver.solve(markets, 300_000, r)
        # Equal split baseline
        n = len(markets)
        x_equal = 300_000 / n
        obj_equal = sum(m.market_objective(x_equal) for m in markets)
        assert sol["objective_value"] >= obj_equal - 1e-3

    def test_budget_zero_raises(self):
        markets = [make_market()]
        with pytest.raises(AssertionError):
            self.solver.solve(markets, 0.0, 0.01)

    def test_no_markets_raises(self):
        with pytest.raises((AssertionError, ValueError)):
            self.solver.solve([], 10_000, 0.01)

    def test_large_budget(self):
        """Solver should handle large budget without numerical issues."""
        markets = make_three_markets(budget=1e9)
        sol = self.solver.solve(markets, 1e8, 0.01)
        assert sol["satisfied_budget"]

    def test_tiny_budget(self):
        """Solver should handle very small budgets."""
        markets = [make_market(budget=1.0)]
        sol = self.solver.solve(markets, 1e-3, 0.01)
        assert abs(sol["total_allocation"] - 1e-3) < 1e-6
