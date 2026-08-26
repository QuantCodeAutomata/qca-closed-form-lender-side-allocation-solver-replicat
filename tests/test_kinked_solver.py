"""Tests for the kinked closed-form solver and adaptive wrapper.

Tests cover: regime admissibility, branch consistency, budget constraint,
KKT conditions, kink reparameterization, edge cases, and numerical stability.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.interest_rate_models import KinkedMarket
from src.solvers.adaptive_wrapper import AdaptiveSolver, convert_adaptive_to_kinked
from src.solvers.kinked_solver import KinkedSolver


# ── Helpers ──────────────────────────────────────────────────────────────────

def make_kinked_market(
    S=1_000_000, B=850_000, u_star=0.9,
    r_base=0.02, r_slope1=0.05, r_slope2=0.5,
    budget=500_000, market_id="K-TEST"
):
    return KinkedMarket(S_bar=S, B_bar=B, u_star=u_star, r_base=r_base,
                        r_slope1=r_slope1, r_slope2=r_slope2,
                        x_min=0.0, x_max=budget, market_id=market_id)


def make_mixed_markets(budget):
    """Mix of below-kink and above-kink markets."""
    return [
        # Below-kink (u_bar=0.85 < u*=0.9)
        KinkedMarket(S_bar=1_000_000, B_bar=850_000, u_star=0.9, r_base=0.02,
                     r_slope1=0.05, r_slope2=0.5, x_min=0, x_max=budget),
        # Above-kink (u_bar=0.95 >= u*=0.9)
        KinkedMarket(S_bar=1_000_000, B_bar=950_000, u_star=0.9, r_base=0.01,
                     r_slope1=0.04, r_slope2=0.6, x_min=0, x_max=budget),
        # Below-kink (u_bar=0.7)
        KinkedMarket(S_bar=500_000, B_bar=350_000, u_star=0.9, r_base=0.03,
                     r_slope1=0.06, r_slope2=0.4, x_min=0, x_max=budget),
    ]


# ── KinkedMarket model tests ─────────────────────────────────────────────────

class TestKinkedMarket:
    def test_kink_allocation_formula(self):
        """x_kink = B/u* - S."""
        m = make_kinked_market(S=1000, B=900, u_star=0.9)
        expected = 900 / 0.9 - 1000  # = 0
        assert abs(m.x_kink - expected) < 1e-10

    def test_kink_allocation_positive(self):
        """For u_bar > u*, x_kink should be achievable (could be negative)."""
        m = make_kinked_market(S=1_000_000, B=950_000, u_star=0.9)
        # x_kink = 950000/0.9 - 1000000 = 55555.56
        assert m.x_kink > 0

    def test_kink_allocation_below_kink_market(self):
        """For u_bar < u*, x_kink is negative (can't reach kink by adding supply)."""
        m = make_kinked_market(S=1_000_000, B=800_000, u_star=0.9)
        # u_bar = 0.8 < 0.9, x_kink = 800000/0.9 - 1000000 < 0
        assert m.x_kink < 0

    def test_borrow_rate_continuity_at_kink(self):
        """Borrow rate is continuous at u*."""
        m = make_kinked_market(r_base=0.02, r_slope1=0.05, r_slope2=0.4)
        b_below = m.borrow_rate(m.u_star - 1e-10)
        b_above = m.borrow_rate(m.u_star + 1e-10)
        assert abs(b_below - b_above) < 1e-6

    def test_borrow_rate_slope_changes_at_kink(self):
        """Slope after kink should differ from before."""
        m = make_kinked_market(r_slope1=0.05, r_slope2=0.4)
        eps = 1e-5
        slope_before = (m.borrow_rate(m.u_star) - m.borrow_rate(m.u_star - eps)) / eps
        slope_after = (m.borrow_rate(m.u_star + eps) - m.borrow_rate(m.u_star)) / eps
        assert slope_after > slope_before  # steeper post-kink if slope2/(1-u*)>slope1/u*

    def test_market_objective_formula_matches(self):
        """market_objective and market_objective_formula must agree."""
        m = make_kinked_market()
        for x in [0, 100, 50_000, 200_000]:
            v1 = m.market_objective(x)
            v2 = m.market_objective_formula(x)
            assert abs(v1 - v2) < 1e-6 * max(abs(v1), 1), f"x={x}: {v1} vs {v2}"

    def test_market_objective_zero_allocation(self):
        m = make_kinked_market()
        assert m.market_objective(0.0) == 0.0

    def test_invalid_slope_params(self):
        with pytest.raises((ValueError, AssertionError)):
            KinkedMarket(S_bar=1000, B_bar=800, u_star=0.9, r_base=-0.1,
                         r_slope1=0.05, r_slope2=0.4, x_min=0, x_max=2000)


# ── KinkedSolver tests ───────────────────────────────────────────────────────

class TestKinkedSolver:
    def setup_method(self):
        self.solver = KinkedSolver()

    def test_budget_constraint_satisfied(self):
        markets = make_mixed_markets(500_000)
        sol = self.solver.solve(markets, 500_000, 0.03)
        assert sol["satisfied_budget"], f"Budget residual: {sol.get('budget_residual', 'N/A')}"
        assert abs(sol["total_allocation"] - 500_000) < 1.0

    def test_allocations_nonnegative(self):
        markets = make_mixed_markets(300_000)
        sol = self.solver.solve(markets, 300_000, 0.02)
        assert all(x >= -1e-8 for x in sol["allocations"])
        assert sol["x0"] >= -1e-8

    def test_allocations_within_bounds(self):
        markets = make_mixed_markets(300_000)
        sol = self.solver.solve(markets, 300_000, 0.02)
        for m, x in zip(markets, sol["allocations"]):
            assert x >= m.x_min - 1e-8
            assert x <= m.x_max + 1e-8

    def test_kkt_x0_positive_implies_lambda_eq_r(self):
        markets = make_mixed_markets(500_000)
        r = 10.0  # force external
        sol = self.solver.solve(markets, 500_000, r)
        if sol["x0"] > 1e-6:
            assert abs(sol["lambda_star"] - r) < 1e-6, \
                f"KKT violated: x0={sol['x0']:.2f}, lambda*={sol['lambda_star']:.6f}, r={r}"

    def test_kkt_lambda_above_r_implies_x0_zero(self):
        markets = make_mixed_markets(100_000)
        r = 0.001
        sol = self.solver.solve(markets, 100_000, r)
        if sol["lambda_star"] > r + 1e-8:
            assert sol["x0"] <= 1e-6

    def test_saturated_all_external(self):
        """With very high external rate, x0 should absorb all budget."""
        markets = make_mixed_markets(100_000)
        sol = self.solver.solve(markets, 100_000, r_external=100.0)
        assert sol["saturated"] or sol["x0"] > 0.5 * 100_000

    def test_regime_admissibility(self):
        """Below-kink market should have regime {1}; above-kink should have {1,2} or {2}."""
        below = KinkedMarket(S_bar=1000, B_bar=700, u_star=0.9,
                             r_base=0.0, r_slope1=0.05, r_slope2=0.5, x_min=0, x_max=1000)
        above = KinkedMarket(S_bar=1000, B_bar=950, u_star=0.9,
                             r_base=0.0, r_slope1=0.05, r_slope2=0.5, x_min=0, x_max=1000)

        below_regimes = self.solver.compute_admissible_regimes(below, budget=1000)
        above_regimes = self.solver.compute_admissible_regimes(above, budget=1000)

        assert below_regimes == {1}, f"Below-kink should be {{1}}, got {below_regimes}"
        assert above_regimes in ({1, 2}, {2}), f"Above-kink should be {{1,2}} or {{2}}, got {above_regimes}"

    def test_branch_consistency(self):
        """Allocations in regime-1 should produce u <= u*; regime-2 should produce u >= u*."""
        market = KinkedMarket(S_bar=1_000_000, B_bar=950_000, u_star=0.9,
                              r_base=0.02, r_slope1=0.05, r_slope2=0.5, x_min=0, x_max=1_000_000)
        sol = self.solver.solve([market], 200_000, 0.03)
        x_i = sol["allocations"][0]
        u_post = market.B_bar / (market.S_bar + x_i)
        regimes = sol["regimes"]
        if regimes and regimes[0] == 1:
            assert u_post <= market.u_star + 1e-8, f"Regime 1 but u={u_post:.4f} > u*={market.u_star}"
        elif regimes and regimes[0] == 2:
            assert u_post >= market.u_star - 1e-8, f"Regime 2 but u={u_post:.4f} < u*={market.u_star}"

    def test_scenario_enumeration_multiple_above_kink(self):
        """With multiple above-kink markets, more scenarios should be tried."""
        markets = [
            KinkedMarket(S_bar=1000, B_bar=950, u_star=0.9, r_base=0.0, r_slope1=0.05, r_slope2=0.5, x_min=0, x_max=1000),
            KinkedMarket(S_bar=1000, B_bar=920, u_star=0.9, r_base=0.0, r_slope1=0.05, r_slope2=0.6, x_min=0, x_max=1000),
        ]
        sol = self.solver.solve(markets, 200, 0.01)
        assert sol["n_scenarios_tried"] > 1

    def test_no_scenarios_feasible_falls_back(self):
        """Solver should not crash when all scenarios are infeasible; should return some allocation."""
        # Degenerate case: force budget below minimum kink
        markets = [make_kinked_market(S=1000, B=990, u_star=0.9, budget=1.0)]
        sol = self.solver.solve(markets, 1.0, 0.0)
        assert "allocations" in sol

    def test_synthetic_paper_five_markets(self):
        """Reproduce paper's 5-market synthetic problem roughly (Table 4)."""
        params = [
            (923, 1000, 0.178),
            (936, 1000, 0.166),
            (920, 1000, 0.200),
            (924, 1000, 0.187),
            (943, 1000, 0.200),
        ]
        markets = [
            KinkedMarket(S_bar=float(S), B_bar=float(B), u_star=0.9,
                         r_base=0.0, r_slope1=0.05, r_slope2=r2,
                         x_min=0.0, x_max=300.0, market_id=f"SYN-{i+1}")
            for i, (B, S, r2) in enumerate(params)
        ]
        sol = self.solver.solve(markets, 300.0, 0.0)
        assert sol["satisfied_budget"]
        apy = sol["objective_value"] / 300.0
        assert apy > 0.03, f"Expected APY > 3%, got {apy*100:.2f}%"  # > single-start SLSQP reference

    def test_single_market_linear_regime(self):
        """Single below-kink market should give unique solution."""
        m = KinkedMarket(S_bar=10_000, B_bar=8_000, u_star=0.9,
                         r_base=0.0, r_slope1=0.05, r_slope2=0.5, x_min=0, x_max=5_000)
        sol = self.solver.solve([m], 5_000, 0.01)
        assert sol["satisfied_budget"]

    def test_budget_zero_raises(self):
        markets = [make_kinked_market()]
        with pytest.raises(AssertionError):
            self.solver.solve(markets, 0.0, 0.01)

    def test_no_markets_raises(self):
        with pytest.raises((AssertionError, ValueError)):
            self.solver.solve([], 1000, 0.01)


# ── AdaptiveSolver / reparameterization tests ────────────────────────────────

class TestAdaptiveSolver:
    K_D = 4.0
    U_STAR = 0.9

    def test_conversion_r_base(self):
        """r_base = r_target / k_d (equation 18)."""
        r_target = 0.055
        km = convert_adaptive_to_kinked(
            S_bar=1e6, B_bar=8.5e5, r_target=r_target, x_min=0, x_max=1e6
        )
        expected = r_target / self.K_D
        assert abs(km.r_base - expected) < 1e-12

    def test_conversion_r_slope1(self):
        """r_slope1 = r_target * (1 - 1/k_d)."""
        r_target = 0.055
        km = convert_adaptive_to_kinked(
            S_bar=1e6, B_bar=8.5e5, r_target=r_target, x_min=0, x_max=1e6
        )
        expected = r_target * (1 - 1.0 / self.K_D)
        assert abs(km.r_slope1 - expected) < 1e-12

    def test_conversion_r_slope2(self):
        """r_slope2 = r_target * (k_d - 1)."""
        r_target = 0.055
        km = convert_adaptive_to_kinked(
            S_bar=1e6, B_bar=8.5e5, r_target=r_target, x_min=0, x_max=1e6
        )
        expected = r_target * (self.K_D - 1)
        assert abs(km.r_slope2 - expected) < 1e-12

    def test_conversion_u_star_fixed(self):
        """u* should be exactly 0.9 after conversion."""
        km = convert_adaptive_to_kinked(
            S_bar=1e6, B_bar=8.5e5, r_target=0.04, x_min=0, x_max=1e6
        )
        assert abs(km.u_star - 0.9) < 1e-12

    def test_adaptive_solver_budget_satisfied(self):
        adpt_data = [
            {"S_bar": 1e6, "B_bar": 8.5e5, "r_target": 0.055, "x_min": 0, "x_max": 5e5, "market_id": "A"},
            {"S_bar": 2e6, "B_bar": 1.75e6, "r_target": 0.048, "x_min": 0, "x_max": 5e5, "market_id": "B"},
        ]
        solver = AdaptiveSolver()
        sol = solver.solve(adpt_data, 500_000, 0.02)
        assert sol["satisfied_budget"]
        assert abs(sol["total_allocation"] - 500_000) < 1.0

    def test_adaptive_slope_condition(self):
        """For Morpho k_d=4: r_slope2/(1-u*) should > r_slope1/u* (usual condition)."""
        r_target = 0.06
        km = convert_adaptive_to_kinked(S_bar=1e6, B_bar=8.5e5, r_target=r_target, x_min=0, x_max=1e6)
        lhs = km.r_slope2 / (1 - km.u_star)   # r_slope2/(1-u*)
        rhs = km.r_slope1 / km.u_star           # r_slope1/u*
        assert lhs > rhs, f"Slope condition violated: {lhs:.4f} <= {rhs:.4f}"

    def test_adaptive_kkt_consistency(self):
        """KKT check: x0>0 => lambda=r, lambda>r => x0=0."""
        adpt_data = [
            {"S_bar": 1e6, "B_bar": 8.5e5, "r_target": 0.055, "x_min": 0, "x_max": 3e5},
            {"S_bar": 2e6, "B_bar": 1.7e6, "r_target": 0.048, "x_min": 0, "x_max": 3e5},
        ]
        r = 0.03
        sol = AdaptiveSolver().solve(adpt_data, 300_000, r)
        if sol["x0"] > 1e-6:
            assert abs(sol["lambda_star"] - r) < 1e-7
        if sol["lambda_star"] > r + 1e-7:
            assert sol["x0"] <= 1e-6

    def test_zero_r_target_raises(self):
        """r_target=0 should raise or warn (degenerate case)."""
        with pytest.raises((ValueError, AssertionError)):
            convert_adaptive_to_kinked(S_bar=1e6, B_bar=8.5e5, r_target=0.0, x_min=0, x_max=1e6)

    def test_multiple_targets_different_outcomes(self):
        """Higher r_target should generally give higher APY when budget is small."""
        def solve_one(r_target):
            data = [{"S_bar": 1e6, "B_bar": 8.5e5, "r_target": r_target, "x_min": 0, "x_max": 1e5}]
            sol = AdaptiveSolver().solve(data, 1_000, 0.01)
            return sol["objective_value"]

        obj_low = solve_one(0.02)
        obj_high = solve_one(0.10)
        assert obj_high > obj_low, "Higher target rate should give better objective"
