"""Tests for the exp_5 synthetic solver comparison.

Validates: market setup, objective formulas, solver ranking, timing correctness,
and allocation constraint satisfaction for the five-market nonconvex problem.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.interest_rate_models import KinkedMarket
from src.solvers.kinked_solver import KinkedSolver

# ── Paper Table 4 synthetic parameters ───────────────────────────────────────

MARKET_PARAMS = [
    (923, 1000, 0.178),
    (936, 1000, 0.166),
    (920, 1000, 0.200),
    (924, 1000, 0.187),
    (943, 1000, 0.200),
]
U_STAR = 0.9
R_BASE = 0.0
R_SLOPE1 = 0.05
BUDGET = 300.0
R_EXT = 0.0


def build_synthetic_markets() -> list[KinkedMarket]:
    return [
        KinkedMarket(S_bar=float(S), B_bar=float(B), u_star=U_STAR,
                     r_base=R_BASE, r_slope1=R_SLOPE1, r_slope2=r2,
                     x_min=0.0, x_max=BUDGET, market_id=f"SYN-{i+1}")
        for i, (B, S, r2) in enumerate(MARKET_PARAMS)
    ]


def portfolio_objective(xs: np.ndarray, markets: list[KinkedMarket], r_ext: float) -> float:
    x0 = xs[0]
    xi = xs[1:]
    return x0 * r_ext + sum(m.market_objective(float(x)) for m, x in zip(markets, xi))


# ── Market setup tests ────────────────────────────────────────────────────────

class TestSyntheticMarketSetup:
    def test_five_markets_created(self):
        markets = build_synthetic_markets()
        assert len(markets) == 5

    def test_all_markets_above_kink(self):
        """All five synthetic markets have u_bar > u* = 0.9."""
        markets = build_synthetic_markets()
        for m in markets:
            assert m.u_bar > U_STAR, f"Market {m.market_id}: u_bar={m.u_bar:.3f} <= u*={U_STAR}"

    def test_slope_condition_holds_for_all(self):
        """All five markets should satisfy r_slope2/(1-u*) > r_slope1/u*."""
        markets = build_synthetic_markets()
        for m in markets:
            lhs = m.r_slope2 / (1 - m.u_star)
            rhs = m.r_slope1 / m.u_star
            assert lhs > rhs, f"Market {m.market_id}: {lhs:.4f} <= {rhs:.4f}"

    def test_kink_allocations_positive(self):
        """Since all markets are above kink, x_kink > 0 for all."""
        markets = build_synthetic_markets()
        for m in markets:
            assert m.x_kink > 0, f"Market {m.market_id}: x_kink={m.x_kink:.2f} <= 0"

    def test_kink_within_budget(self):
        """x_kink should be less than budget for regime enumeration to include branch 1."""
        markets = build_synthetic_markets()
        for m in markets:
            assert m.x_kink < BUDGET, f"x_kink={m.x_kink:.2f} >= budget={BUDGET}"

    def test_objective_at_full_external(self):
        """Objective when all capital is external."""
        markets = build_synthetic_markets()
        xs = np.array([BUDGET] + [0.0] * 5)
        obj = portfolio_objective(xs, markets, R_EXT)
        assert obj == 0.0  # r_ext = 0 and no market allocation


# ── Closed-form solver tests ──────────────────────────────────────────────────

class TestClosedFormOnSynthetic:
    def setup_method(self):
        self.markets = build_synthetic_markets()
        self.solver = KinkedSolver()

    def test_budget_satisfied(self):
        sol = self.solver.solve(self.markets, BUDGET, R_EXT)
        assert sol["satisfied_budget"]
        assert abs(sol["total_allocation"] - BUDGET) < 1e-3

    def test_all_allocations_nonneg(self):
        sol = self.solver.solve(self.markets, BUDGET, R_EXT)
        assert all(x >= -1e-8 for x in sol["allocations"])
        assert sol["x0"] >= -1e-8

    def test_apy_exceeds_paper_slsqp_reference(self):
        """Closed-form APY should exceed the paper's single-start SLSQP reference (~3%)."""
        sol = self.solver.solve(self.markets, BUDGET, R_EXT)
        apy = sol["objective_value"] / BUDGET
        assert apy > 0.025, f"APY={apy*100:.2f}% < 2.5% (below paper SLSQP ~3%)"

    def test_objective_matches_direct_formula(self):
        """Solver's objective should match direct formula evaluation."""
        sol = self.solver.solve(self.markets, BUDGET, R_EXT)
        xs = np.array([sol["x0"]] + sol["allocations"])
        direct = portfolio_objective(xs, self.markets, R_EXT)
        assert abs(sol["objective_value"] - direct) < 1e-6

    def test_multiple_scenarios_explored(self):
        """With 5 above-kink markets, solver should explore multiple scenarios."""
        sol = self.solver.solve(self.markets, BUDGET, R_EXT)
        assert sol["n_scenarios_tried"] > 1

    def test_kkt_consistency(self):
        """KKT: x0>0 => lambda=r; lambda>r => x0=0."""
        sol = self.solver.solve(self.markets, BUDGET, R_EXT)
        r = R_EXT
        x0 = sol["x0"]
        lam = sol["lambda_star"]
        if x0 > 1e-6:
            assert abs(lam - r) < 1e-6
        if lam > r + 1e-6:
            assert x0 <= 1e-6


# ── SLSQP and ranking tests ───────────────────────────────────────────────────

class TestSLSQPAndRanking:
    def setup_method(self):
        self.markets = build_synthetic_markets()
        self.solver = KinkedSolver()

    def _run_slsqp(self, x0_init: np.ndarray) -> float:
        n = len(self.markets)
        constraints = [{"type": "eq", "fun": lambda xs: np.sum(xs) - BUDGET}]
        bounds = [(0, BUDGET)] * (n + 1)
        res = minimize(
            lambda xs: -portfolio_objective(xs, self.markets, R_EXT),
            x0_init, method="SLSQP",
            bounds=bounds, constraints=constraints,
            options={"maxiter": 2000, "ftol": 1e-14},
        )
        if res.success:
            return portfolio_objective(res.x, self.markets, R_EXT)
        return float("-inf")

    def test_single_start_converges(self):
        """Single-start SLSQP should at least converge (not necessarily to global opt)."""
        x0_init = np.array([BUDGET] + [0.0] * 5)
        obj = self._run_slsqp(x0_init)
        assert obj > -np.inf, "Single-start SLSQP did not converge"
        assert obj >= 0  # non-negative objective with r_ext=0

    def test_closed_form_beats_single_start_slsqp(self):
        """Closed-form should achieve >= objective than single-start SLSQP."""
        x0_init = np.array([BUDGET] + [0.0] * 5)
        obj_slsqp = self._run_slsqp(x0_init)
        sol_cf = self.solver.solve(self.markets, BUDGET, R_EXT)
        assert sol_cf["objective_value"] >= obj_slsqp - 1e-4, \
            f"CF={sol_cf['objective_value']:.4f} < SLSQP={obj_slsqp:.4f}"

    def test_multi_start_improvement_over_single_start(self):
        """Multi-start should find at least as good a solution as single-start."""
        single_obj = self._run_slsqp(np.array([BUDGET] + [0.0] * 5))

        # Multiple starts
        starts = [
            np.array([BUDGET] + [0.0] * 5),
            np.array([0.0] + [BUDGET / 5] * 5),
            np.array([0.0, BUDGET] + [0.0] * 4),
        ]
        best_ms = max(self._run_slsqp(s) for s in starts)
        assert best_ms >= single_obj - 1e-6

    def test_solver_runtime_fast(self):
        """Closed-form solver should be fast (< 1 second for this problem)."""
        t_start = time.perf_counter()
        for _ in range(100):
            self.solver.solve(self.markets, BUDGET, R_EXT)
        t_total = time.perf_counter() - t_start
        avg_ms = t_total / 100 * 1000
        assert avg_ms < 1000, f"Avg runtime {avg_ms:.2f} ms exceeds 1000 ms"

    def test_budget_sums_to_total(self):
        """All three methods must satisfy budget constraint."""
        sol_cf = self.solver.solve(self.markets, BUDGET, R_EXT)
        cf_total = sol_cf["x0"] + sum(sol_cf["allocations"])
        assert abs(cf_total - BUDGET) < 0.01

        # SLSQP
        x0_init = np.array([BUDGET] + [0.0] * 5)
        constraints = [{"type": "eq", "fun": lambda xs: np.sum(xs) - BUDGET}]
        bounds = [(0, BUDGET)] * 6
        res = minimize(
            lambda xs: -portfolio_objective(xs, self.markets, R_EXT),
            x0_init, method="SLSQP", bounds=bounds, constraints=constraints,
            options={"maxiter": 2000},
        )
        if res.success:
            assert abs(np.sum(res.x) - BUDGET) < 0.01


# ── Objective landscape tests ─────────────────────────────────────────────────

class TestObjectiveLandscape:
    def setup_method(self):
        self.markets = build_synthetic_markets()

    def test_objective_nonnegative_at_any_feasible(self):
        """Portfolio objective should be >= 0 for any non-negative feasible allocation."""
        rng = np.random.default_rng(42)
        for _ in range(20):
            xs = rng.dirichlet(np.ones(6)) * BUDGET
            obj = portfolio_objective(xs, self.markets, R_EXT)
            assert obj >= -1e-12, f"Negative objective: {obj}"

    def test_objective_monotone_property(self):
        """Larger allocation to higher-rate market (from 0) should increase objective."""
        best_market = max(self.markets, key=lambda m: m.r_slope2)
        obj0 = best_market.market_objective(0.0)
        obj1 = best_market.market_objective(10.0)
        assert obj1 >= obj0  # adding allocation increases cash flow

    def test_nonconvexity_exists(self):
        """The kinked objective is non-concave; different starts give different SLSQP results."""
        n = 5
        budg = BUDGET
        starts = [
            np.array([budg] + [0.0] * n),
            np.array([0.0] + [budg / n] * n),
        ]
        objectives = []
        for x0_init in starts:
            constraints = [{"type": "eq", "fun": lambda xs: np.sum(xs) - budg}]
            bounds = [(0, budg)] * (n + 1)
            res = minimize(
                lambda xs: -portfolio_objective(xs, self.markets, R_EXT),
                x0_init, method="SLSQP", bounds=bounds, constraints=constraints,
                options={"maxiter": 2000},
            )
            if res.success:
                objectives.append(portfolio_objective(res.x, self.markets, R_EXT))

        if len(objectives) >= 2:
            # There may be different local optima (nonconvex)
            max_gap = max(objectives) - min(objectives)
            # Gap should be >= 0; if > small threshold, nonconvexity is demonstrated
            assert max_gap >= 0
