"""Tests for kink non-optimality analysis (exp_2 methodology).

Validates threshold computations, slope condition checks, interval emptiness,
and local objective perturbations around the kink.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.analysis.kink_checks import (
    compute_kink_allocation,
    compute_lambda_thresholds,
    evaluate_objective_around_kink,
    run_kink_nonoptimality_grid,
    slope_condition_holds,
    threshold_interval_empty,
)
from src.models.interest_rate_models import KinkedMarket


# ── Fixtures ─────────────────────────────────────────────────────────────────

def make_above_kink_market(r_slope2: float = 0.5) -> KinkedMarket:
    """Market with u_bar > u*, so kink is reachable."""
    return KinkedMarket(
        S_bar=1000.0, B_bar=950.0, u_star=0.9,
        r_base=0.0, r_slope1=0.05, r_slope2=r_slope2,
        x_min=0.0, x_max=1000.0,
    )


def make_below_kink_market() -> KinkedMarket:
    """Market with u_bar < u*, so kink is not reachable by adding supply."""
    return KinkedMarket(
        S_bar=1000.0, B_bar=700.0, u_star=0.9,
        r_base=0.0, r_slope1=0.05, r_slope2=0.5,
        x_min=0.0, x_max=1000.0,
    )


# ── compute_kink_allocation ───────────────────────────────────────────────────

class TestComputeKinkAllocation:
    def test_formula_above_kink(self):
        m = make_above_kink_market()
        x_kink = compute_kink_allocation(m)
        # x_kink = B/u* - S = 950/0.9 - 1000 = 55.56
        expected = 950.0 / 0.9 - 1000.0
        assert abs(x_kink - expected) < 1e-8

    def test_below_kink_market_raises_or_returns_negative(self):
        """For markets that cannot reach the kink, x_kink < 0."""
        m = make_below_kink_market()
        x_kink = compute_kink_allocation(m)
        assert x_kink < 0  # Not reachable

    def test_kink_produces_u_equal_ustar(self):
        """Depositing x_kink into above-kink market should give u = u*."""
        m = make_above_kink_market()
        x_kink = compute_kink_allocation(m)
        u_post = m.B_bar / (m.S_bar + x_kink)
        assert abs(u_post - m.u_star) < 1e-8, f"u_post={u_post:.8f} != u*={m.u_star}"


# ── compute_lambda_thresholds ────────────────────────────────────────────────

class TestComputeLambdaThresholds:
    def test_lam1_formula(self):
        """lambda1 = u* * ((u*/u_bar)*(r_base + r_slope1) + r_slope1*(u*/u_bar - 1))."""
        m = make_above_kink_market()
        lam1, lam2 = compute_lambda_thresholds(m)
        u_bar = m.u_bar
        expected_lam1 = m.u_star * (
            (m.u_star / u_bar) * (m.r_base + m.r_slope1)
            + m.r_slope1 * (m.u_star / u_bar - 1)
        )
        assert abs(lam1 - expected_lam1) < 1e-12

    def test_lam2_formula(self):
        """lambda2 = u* * ((u*/u_bar)*(r_base + r_slope1) + (r_slope2*u*/(1-u*))*(u*/u_bar - 1))."""
        m = make_above_kink_market()
        lam1, lam2 = compute_lambda_thresholds(m)
        u_bar = m.u_bar
        expected_lam2 = m.u_star * (
            (m.u_star / u_bar) * (m.r_base + m.r_slope1)
            + (m.r_slope2 * m.u_star / (1 - m.u_star)) * (m.u_star / u_bar - 1)
        )
        assert abs(lam2 - expected_lam2) < 1e-12

    def test_thresholds_are_finite(self):
        m = make_above_kink_market()
        lam1, lam2 = compute_lambda_thresholds(m)
        assert np.isfinite(lam1)
        assert np.isfinite(lam2)


# ── slope_condition_holds ─────────────────────────────────────────────────────

class TestSlopeCondition:
    def test_holds_when_slope2_large(self):
        """r_slope2/(1-u*) > r_slope1/u* should hold for large slope2."""
        m = make_above_kink_market(r_slope2=0.5)  # 0.5/0.1=5 > 0.05/0.9=0.0556
        assert slope_condition_holds(m)

    def test_violated_when_slope2_small(self):
        """Slope condition violated when r_slope2 is very small."""
        m = make_above_kink_market(r_slope2=0.001)  # 0.001/0.1=0.01 < 0.0556
        assert not slope_condition_holds(m)

    def test_boundary_case(self):
        """At exact equality (r_slope2/(1-u*)=r_slope1/u*), condition is False."""
        # r_slope1/u* = 0.05/0.9 ≈ 0.0556, r_slope2/(1-u*) = r_slope2/0.1
        # r_slope2 = 0.0556 * 0.1 = 0.00556
        r_slope2_boundary = (0.05 / 0.9) * (1 - 0.9)
        m = make_above_kink_market(r_slope2=r_slope2_boundary)
        # At exact equality, strict inequality fails
        assert not slope_condition_holds(m)


# ── threshold_interval_empty ─────────────────────────────────────────────────

class TestThresholdIntervalEmpty:
    def test_empty_when_slope_condition_holds(self):
        """When slope condition holds, lam1 > lam2 (interval empty)."""
        m = make_above_kink_market(r_slope2=0.5)
        assert slope_condition_holds(m)
        assert threshold_interval_empty(m)

    def test_not_empty_when_slope_condition_violated(self):
        """When slope condition violated, lam1 <= lam2 (interval non-empty)."""
        m = make_above_kink_market(r_slope2=0.001)
        assert not slope_condition_holds(m)
        assert not threshold_interval_empty(m)

    def test_consistency_with_lam_values(self):
        """threshold_interval_empty should be consistent with lam1 > lam2."""
        for r_slope2 in [0.001, 0.01, 0.1, 0.5, 1.0]:
            m = make_above_kink_market(r_slope2=r_slope2)
            lam1, lam2 = compute_lambda_thresholds(m)
            expected_empty = lam1 > lam2
            assert threshold_interval_empty(m) == expected_empty


# ── evaluate_objective_around_kink ────────────────────────────────────────────

class TestEvaluateObjectiveAroundKink:
    def test_returns_dataframe(self):
        m = make_above_kink_market()
        df = evaluate_objective_around_kink(m, [1.0, 0.1, 0.01])
        assert len(df) == 3
        assert "f_kink" in df.columns
        assert "f_minus" in df.columns
        assert "f_plus" in df.columns

    def test_kink_is_dominated_when_slope_condition_holds(self):
        """When slope condition holds, objective at kink should be dominated."""
        m = make_above_kink_market(r_slope2=0.5)
        df = evaluate_objective_around_kink(m, [0.01 * m.S_bar])
        # At least one perturbation should dominate the kink
        assert df["locally_dominated"].any(), \
            f"Expected kink to be dominated under slope condition, but: {df}"

    def test_kink_value_consistent(self):
        """f_kink should equal market_objective(x_kink) for all eps."""
        m = make_above_kink_market()
        x_kink = compute_kink_allocation(m)
        expected_f_kink = m.market_objective(x_kink)
        df = evaluate_objective_around_kink(m, [1.0, 0.1])
        for f_kink in df["f_kink"]:
            assert abs(f_kink - expected_f_kink) < 1e-10

    def test_all_objective_values_finite(self):
        m = make_above_kink_market()
        df = evaluate_objective_around_kink(m, [1e-2, 1e-4, 1e-6])
        assert df["f_minus"].notna().all()
        assert df["f_kink"].notna().all()
        assert df["f_plus"].notna().all()

    def test_locally_dominated_column_binary(self):
        m = make_above_kink_market()
        df = evaluate_objective_around_kink(m, [1.0])
        assert df["locally_dominated"].dtype == bool or df["locally_dominated"].isin([True, False]).all()


# ── run_kink_nonoptimality_grid ───────────────────────────────────────────────

class TestKinkNonoptimalityGrid:
    def test_returns_nonempty_dataframe(self):
        df = run_kink_nonoptimality_grid(
            u_bar_values=[0.92, 0.95],
            r_slope1_values=[0.05],
            r_slope2_values=[0.01, 0.5],
            S_bar=1000.0, u_star=0.9, r_base=0.0, budget=1000.0,
        )
        assert len(df) > 0
        assert "slope_condition_holds" in df.columns
        assert "interval_empty" in df.columns

    def test_slope_condition_consistent_with_interval(self):
        """In all cases, slope_condition_holds must iff interval is empty."""
        df = run_kink_nonoptimality_grid(
            u_bar_values=[0.92, 0.96],
            r_slope1_values=[0.03, 0.07],
            r_slope2_values=[0.002, 0.3, 0.8],
            S_bar=1000.0, u_star=0.9, r_base=0.0, budget=1000.0,
        )
        # slope_condition_holds <=> interval_empty
        mismatches = df[df["slope_condition_holds"] != df["interval_empty"]]
        assert len(mismatches) == 0, f"Mismatches: {mismatches}"

    def test_required_columns_present(self):
        df = run_kink_nonoptimality_grid(
            u_bar_values=[0.93],
            r_slope1_values=[0.05],
            r_slope2_values=[0.4],
            S_bar=1000.0, u_star=0.9, r_base=0.0, budget=1000.0,
        )
        required = {"u_bar", "r_slope1", "r_slope2", "slope_condition_holds",
                    "lam1", "lam2", "interval_empty", "locally_dominated_any_eps"}
        assert required.issubset(set(df.columns))

    def test_all_cases_sc_holds_have_empty_interval(self):
        """Every case where slope condition holds must have empty threshold interval."""
        df = run_kink_nonoptimality_grid(
            u_bar_values=[0.91, 0.95, 0.99],
            r_slope1_values=[0.04, 0.06],
            r_slope2_values=[0.5, 1.0, 2.0],
            S_bar=1000.0, u_star=0.9, r_base=0.0, budget=1000.0,
        )
        sc_holds = df[df["slope_condition_holds"]]
        assert sc_holds["interval_empty"].all(), \
            f"Non-empty intervals found under slope condition: {sc_holds[~sc_holds['interval_empty']]}"

    def test_negative_control_slope_condition_violated(self):
        """Cases with very low r_slope2 should violate slope condition."""
        df = run_kink_nonoptimality_grid(
            u_bar_values=[0.95],
            r_slope1_values=[0.05],
            r_slope2_values=[0.001],  # 0.001/0.1 = 0.01 < 0.05/0.9
            S_bar=1000.0, u_star=0.9, r_base=0.0, budget=1000.0,
        )
        assert not df["slope_condition_holds"].any()

    def test_grid_with_varying_u_bar_above_kink_only(self):
        """Only u_bar > u* cases should be included (below-kink markets skipped)."""
        df = run_kink_nonoptimality_grid(
            u_bar_values=[0.50, 0.70, 0.85, 0.92, 0.95],  # first three below u*
            r_slope1_values=[0.05],
            r_slope2_values=[0.4],
            S_bar=1000.0, u_star=0.9, r_base=0.0, budget=1000.0,
        )
        # All returned rows should have u_bar > u* (below-kink markets can't be checked)
        assert (df["u_bar"] > 0.9).all() or len(df) == 0
