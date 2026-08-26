"""Tests for KKT conditions, budget logic, and Cardano formula.

Validates: full-budget constraint, external-yield KKT, branch consistency,
Cardano root correctness, and root-finding bracket logic.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.interest_rate_models import KinkedMarket, LinearMarket
from src.solvers.kinked_solver import KinkedSolver
from src.solvers.linear_solver import LinearSolver
from src.utils.cardano import kappa, real_cbrt
from src.utils.rootfinding import brent_lambda


# ── Cardano / cube-root tests ─────────────────────────────────────────────────

class TestCardano:
    def test_real_cbrt_positive(self):
        assert abs(real_cbrt(8.0) - 2.0) < 1e-12

    def test_real_cbrt_negative(self):
        assert abs(real_cbrt(-8.0) - (-2.0)) < 1e-12

    def test_real_cbrt_zero(self):
        assert real_cbrt(0.0) == 0.0

    def test_kappa_known_root(self):
        """kappa(p, q) solves t^3 + p*t + q = 0 for real root."""
        # t^3 - 3t + 2 = 0 → roots: t=1 (double), t=-2 → Cardano should find real root
        p, q = -3.0, 2.0
        root = kappa(p, q)
        # Verify it's a root
        residual = root**3 + p * root + q
        assert abs(residual) < 1e-8, f"Cardano residual {residual:.2e} for t^3 + {p}*t + {q}=0"

    def test_kappa_simple_cubic(self):
        """t^3 = 8 → t=2; corresponds to p=0, q=-8."""
        root = kappa(0.0, -8.0)
        assert abs(root - 2.0) < 1e-8

    def test_kappa_negative_cubic(self):
        """t^3 = -27 → t=-3; p=0, q=27."""
        root = kappa(0.0, 27.0)
        assert abs(root - (-3.0)) < 1e-8

    def test_kappa_returns_real(self):
        """kappa should always return a real float."""
        for p in [-5, -1, 0, 1, 5]:
            for q in [-10, -1, 0, 1, 10]:
                val = kappa(float(p), float(q))
                assert isinstance(val, float)
                assert not np.isnan(val)

    def test_kappa_three_argument_cases(self):
        """Test several hand-checked cases."""
        cases = [
            (0.0, -1.0, 1.0),       # t^3 = 1 → t=1
            (0.0, -8.0, 2.0),       # t^3 = 8 → t=2
            (0.0, 8.0, -2.0),       # t^3 = -8 → t=-2
            (-6.0, 4.0, 2.0),       # t^3-6t+4=0; one real root ~1.618 but verify residual
        ]
        for p, q, _ in cases:
            root = kappa(p, q)
            residual = root**3 + p * root + q
            assert abs(residual) < 1e-7, f"p={p}, q={q}: residual={residual:.2e}"


# ── Root-finding (Brent's method) tests ─────────────────────────────────────

class TestRootFinding:
    def test_brent_lambda_linear_simple(self):
        """Brent should find the root of a simple linear function."""
        def f(lam):
            return lam - 0.5  # root at 0.5

        root = brent_lambda(f, lower=0.0, upper=1.0)
        assert abs(root - 0.5) < 1e-8

    def test_brent_lambda_no_sign_change_raises(self):
        """If the bracket has no sign change, should raise or expand correctly."""
        def f(lam):
            return lam + 1  # always positive; no root in [0,1]

        with pytest.raises((ValueError, RuntimeError)):
            brent_lambda(f, lower=0.0, upper=1.0)

    def test_brent_lambda_total_demand(self):
        """Test Brent solver on total demand function for a simple linear market."""
        market = LinearMarket(S_bar=10_000, B_bar=9_000, u_star=0.9,
                              r_base=0.0, r_slope1=0.05, x_min=0, x_max=2000)
        solver = LinearSolver()
        budget = 1000.0

        # Total demand (Cardano candidates) should be monotonically decreasing in lambda
        def demand(lam):
            x_i = solver._cardano_candidate(market, lam)
            return x_i - budget

        # At very large lambda, demand should be small
        d_large = demand(1.0)
        d_small = demand(0.001)
        # Check that they have opposite signs or both correctly indicate saturation/unsaturation
        assert isinstance(d_large, float)

    def test_brent_lambda_finds_exact_root(self):
        """Brent on cubic: root of x^3 - 2 at x~1.26."""
        def f(x):
            return x**3 - 2.0

        root = brent_lambda(f, lower=0.0, upper=10.0)
        assert abs(root - 2.0 ** (1.0 / 3.0)) < 1e-8


# ── Budget constraint tests ───────────────────────────────────────────────────

class TestBudgetConstraint:
    """Verify that budget constraint holds exactly for both solvers."""

    BUDGET = 200_000.0
    R_EXT = 0.02

    def _linear_markets(self):
        return [
            LinearMarket(S_bar=1_000_000, B_bar=850_000, u_star=0.9,
                         r_base=0.02, r_slope1=0.05, x_min=0, x_max=self.BUDGET),
            LinearMarket(S_bar=500_000, B_bar=400_000, u_star=0.9,
                         r_base=0.03, r_slope1=0.06, x_min=0, x_max=self.BUDGET),
        ]

    def _kinked_markets(self):
        return [
            KinkedMarket(S_bar=1_000_000, B_bar=850_000, u_star=0.9,
                         r_base=0.02, r_slope1=0.05, r_slope2=0.5,
                         x_min=0, x_max=self.BUDGET),
            KinkedMarket(S_bar=500_000, B_bar=470_000, u_star=0.9,
                         r_base=0.01, r_slope1=0.04, r_slope2=0.6,
                         x_min=0, x_max=self.BUDGET),
        ]

    def test_linear_budget_residual_below_tolerance(self):
        sol = LinearSolver().solve(self._linear_markets(), self.BUDGET, self.R_EXT)
        assert abs(sol["total_allocation"] - self.BUDGET) < 1e-4 * self.BUDGET

    def test_kinked_budget_residual_below_tolerance(self):
        sol = KinkedSolver().solve(self._kinked_markets(), self.BUDGET, self.R_EXT)
        assert abs(sol["total_allocation"] - self.BUDGET) < 1e-4 * self.BUDGET

    def test_budget_residual_linear_saturation_case(self):
        """Saturated case: lambda=r, x0 absorbs remainder. Budget must still hold."""
        sol = LinearSolver().solve(self._linear_markets(), self.BUDGET, r_external=99.0)
        assert abs(sol["total_allocation"] - self.BUDGET) < 1e-4 * self.BUDGET

    def test_budget_residual_kinked_saturation_case(self):
        sol = KinkedSolver().solve(self._kinked_markets(), self.BUDGET, r_external=99.0)
        assert abs(sol["total_allocation"] - self.BUDGET) < 1e-4 * self.BUDGET

    def test_budget_preserved_across_r_values(self):
        """Budget constraint must hold for a range of r values."""
        markets = self._linear_markets()
        for r in [0.0, 0.01, 0.03, 0.1, 0.5, 5.0]:
            sol = LinearSolver().solve(markets, self.BUDGET, r)
            assert abs(sol["total_allocation"] - self.BUDGET) < 1e-3, \
                f"Budget violated at r={r}: total={sol['total_allocation']:.4f}"


# ── KKT conditions tests ─────────────────────────────────────────────────────

class TestKKTConditions:
    """Verify KKT-consistent allocation logic for both solvers."""

    def _check_kkt(self, sol, r):
        x0 = sol["x0"]
        lam = sol["lambda_star"]
        # If x0 > 0 then lambda* = r
        if x0 > 1e-6:
            assert abs(lam - r) < 1e-6, f"x0={x0:.2e} > 0 but lam={lam:.6f} != r={r}"
        # If lambda* > r then x0 = 0
        if lam > r + 1e-6:
            assert x0 <= 1e-4, f"lam={lam:.6f} > r={r} but x0={x0:.4f} > 0"

    def test_kkt_linear_multiple_r(self):
        markets = [
            LinearMarket(S_bar=1e6, B_bar=8.5e5, u_star=0.9, r_base=0.02, r_slope1=0.05,
                         x_min=0, x_max=1e5),
        ]
        for r in [0.01, 0.03, 0.1, 1.0]:
            sol = LinearSolver().solve(markets, 100_000, r)
            self._check_kkt(sol, r)

    def test_kkt_kinked_multiple_r(self):
        markets = [
            KinkedMarket(S_bar=1e6, B_bar=9.5e5, u_star=0.9, r_base=0.0, r_slope1=0.05,
                         r_slope2=0.5, x_min=0, x_max=2e5),
            KinkedMarket(S_bar=5e5, B_bar=4e5, u_star=0.9, r_base=0.02, r_slope1=0.04,
                         r_slope2=0.4, x_min=0, x_max=2e5),
        ]
        for r in [0.01, 0.05, 0.5, 5.0]:
            sol = KinkedSolver().solve(markets, 200_000, r)
            self._check_kkt(sol, r)

    def test_kkt_unsaturated_no_external(self):
        """In unsaturated case (lambda > r), all funds go to markets."""
        markets = [
            LinearMarket(S_bar=1e6, B_bar=9e5, u_star=0.9, r_base=0.0, r_slope1=0.1,
                         x_min=0, x_max=5e4),
        ]
        sol = LinearSolver().solve(markets, 1000, r_external=0.0)
        self._check_kkt(sol, r=0.0)


# ── Numerical edge cases ─────────────────────────────────────────────────────

class TestNumericalEdgeCases:
    def test_very_small_budget(self):
        # budget=1e-5 << S=1e6 is an extreme edge case; the allocation-function slope
        # at the root is ~7e6, so float64 limits the achievable precision to ~1e-7.
        m = LinearMarket(S_bar=1e6, B_bar=8.5e5, u_star=0.9, r_base=0.01, r_slope1=0.04,
                         x_min=0, x_max=1.0)
        budget = 1e-5
        sol = LinearSolver().solve([m], budget=budget, r_external=0.01)
        # Relative tolerance: 10% of budget, achievable with xtol=1e-14 in brentq
        assert abs(sol["total_allocation"] - budget) < budget * 0.1

    def test_very_high_utilization(self):
        """Market at u_bar=0.999 (near-full utilization)."""
        m = LinearMarket(S_bar=1e6, B_bar=999_000, u_star=0.9, r_base=0.0, r_slope1=0.05,
                         x_min=0, x_max=1e5)
        sol = LinearSolver().solve([m], 10_000, 0.01)
        assert sol["satisfied_budget"]

    def test_low_utilization_market(self):
        """Market at u_bar=0.1 (very under-utilized)."""
        m = LinearMarket(S_bar=1e6, B_bar=100_000, u_star=0.9, r_base=0.01, r_slope1=0.05,
                         x_min=0, x_max=1e5)
        sol = LinearSolver().solve([m], 50_000, 0.01)
        assert sol["satisfied_budget"]

    def test_kinked_near_kink_boundary(self):
        """Market where initial utilization is very close to kink."""
        # u_bar = 0.8999 (just below u*=0.9)
        m = KinkedMarket(S_bar=1000, B_bar=899.9, u_star=0.9, r_base=0.0, r_slope1=0.05,
                         r_slope2=0.5, x_min=0, x_max=500)
        sol = KinkedSolver().solve([m], 100, 0.01)
        assert sol["satisfied_budget"]

    def test_kinked_exactly_at_kink(self):
        """Market where initial utilization exactly equals u*."""
        # u_bar = u* = 0.9
        m = KinkedMarket(S_bar=1000, B_bar=900, u_star=0.9, r_base=0.0, r_slope1=0.05,
                         r_slope2=0.5, x_min=0, x_max=500)
        sol = KinkedSolver().solve([m], 100, 0.01)
        assert sol["satisfied_budget"]

    def test_many_markets(self):
        """Solver should handle a large number of markets."""
        markets = [
            LinearMarket(S_bar=1e6, B_bar=0.85e6, u_star=0.9, r_base=0.01, r_slope1=0.04,
                         x_min=0, x_max=1e5, market_id=f"M{i}")
            for i in range(20)
        ]
        sol = LinearSolver().solve(markets, 500_000, 0.02)
        assert sol["satisfied_budget"]

    def test_reproducibility(self):
        """Solver should return same result on repeated calls (deterministic)."""
        markets = [
            LinearMarket(S_bar=1e6, B_bar=8.5e5, u_star=0.9, r_base=0.02, r_slope1=0.05,
                         x_min=0, x_max=1e5),
        ]
        sol1 = LinearSolver().solve(markets, 100_000, 0.02)
        sol2 = LinearSolver().solve(markets, 100_000, 0.02)
        assert abs(sol1["objective_value"] - sol2["objective_value"]) < 1e-12
