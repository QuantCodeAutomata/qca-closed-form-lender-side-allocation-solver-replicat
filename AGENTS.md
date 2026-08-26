# AGENTS.md — Repository Context for AI Agents

## Repository Purpose
Closed-form lender-side capital allocation solver replication for DeFi lending markets (Morpho).
Implements and validates the paper's mathematical optimization machinery for linear, kinked,
and adaptive interest-rate models.

## Repository Structure
```
repo/
├── data/                        # Data storage (empty; data fetched at runtime)
├── src/
│   ├── models/interest_rate_models.py   # LinearMarket, KinkedMarket, AdaptiveMarket dataclasses
│   ├── solvers/
│   │   ├── linear_solver.py             # Cardano-based closed-form solver (linear IR model)
│   │   ├── kinked_solver.py             # Regime-enumeration solver (kinked IR model)
│   │   └── adaptive_wrapper.py          # Equation (18) reparameterization + kinked solver
│   ├── utils/
│   │   ├── cardano.py                   # Real-root cubic solver; kappa(p,q) function
│   │   └── rootfinding.py               # Brent wrapper for λ root-finding
│   ├── analysis/kink_checks.py          # Kink non-optimality theorem verification
│   ├── data/
│   │   ├── morpho_graphql.py            # Morpho GraphQL data fetcher (with synthetic fallback)
│   │   └── usdc_universes.py            # Fixed USDC/WETH market universe definitions
│   ├── features/smoothing.py            # Trailing one-day moving-average computation
│   ├── backtests/usdc_backtest.py       # Daily rebalancing backtest loop
│   └── reporting/plots.py              # Matplotlib visualisation helpers
├── exp/
│   ├── exp1_solver_validation.py        # Exp 1: Linear/kinked/adaptive solver validation
│   ├── exp2_kink_nonoptimality.py       # Exp 2: Kink non-optimality theorem
│   ├── exp3_usdc_backtest.py            # Exp 3: USDC prime/core empirical backtest
│   ├── exp4_weth_backtest.py            # Exp 4: WETH appendix backtest
│   └── exp5_synthetic_comparison.py     # Exp 5: SLSQP vs closed-form comparison
├── tests/
│   ├── test_linear_solver.py
│   ├── test_kinked_solver.py
│   ├── test_kkt_conditions.py
│   ├── test_kink_checks.py
│   └── test_synthetic_comparison.py
├── results/                             # Generated outputs (CSV, PNG, RESULTS.md)
├── configs/                             # YAML configs for USDC backtest runs
├── README.md
├── requirements.txt
└── AGENTS.md
```

## Key Mathematical Conventions

### Objective (all models)
maximize  x₀·r + Σᵢ xᵢ·sᵢ(B̄ᵢ/(S̄ᵢ+xᵢ))
subject to Σᵢ xᵢ + x₀ = ξ,  x₀ ≥ 0,  xᵢ ∈ [xᵢmin, xᵢmax]

### Linear borrow curve
b(u) = r_base + (u/u*) · r_slope1

### Kinked borrow curve
b(u) = r_base + (u/u*)·r_slope1                              for u < u*
b(u) = r_base + r_slope1 + ((u−u*)/(1−u*))·r_slope2        for u ≥ u*

### Adaptive → Kinked reparameterization (Equation 18)
r_base   = r_target / k_d
r_slope1 = r_target · (1 − 1/k_d)
r_slope2 = r_target · (k_d − 1)
with u* = 0.9, k_d = 4

### Cardano candidate
κ(p, q) = cbrt((-q + sqrt(-Δ/27))/2) + cbrt((-q - sqrt(-Δ/27))/2)
Δ(p, q) = -(4p³ + 27q²)
x_i*(λ) = clip(κ(p_i¹, q_i¹) − S̄ᵢ,  xᵢmin,  xᵢmax)

### Regime admissibility (kinked solver)
- Regime {1}     if ū_i < u*
- Regime {1,2}   if ū_i ≥ u* AND x_kink ≤ ξ AND λᵢ¹ ≥ r
- Regime {2}     otherwise
where x_kink = B̄ᵢ/u* − S̄ᵢ
      λᵢ¹ = u* · ((u*/ūᵢ)·(r_base+r_slope1) + r_slope1·(u*/ūᵢ−1))

## Known Implementation Details

### Regime clipping convention
- Regime 1 (pre-kink, u ≤ u*): clip candidate to [max(xᵢmin, x_kink), xᵢmax]
  → keeps x above x_kink so post-deposit utilization stays ≤ u*
- Regime 2 (post-kink, u > u*): clip candidate to [xᵢmin, min(xᵢmax, x_kink)]
  → keeps x below x_kink so post-deposit utilization stays ≥ u*

### Branch consistency check
- Regime-1 solution accepted only if x ≥ x_kink (utilization ≤ u*)
- Regime-2 solution accepted only if x ≤ x_kink (utilization ≥ u*)

### KKT conditions
- If x₀ > 0 → λ* = r  (external allocation active)
- If λ* > r → x₀ = 0  (markets fully absorb budget)

## Running Experiments
```bash
# Install dependencies
pip install -r requirements.txt

# Run all tests
pytest tests/ -v

# Run individual experiments
python exp/exp1_solver_validation.py
python exp/exp2_kink_nonoptimality.py
python exp/exp3_usdc_backtest.py
python exp/exp4_weth_backtest.py
python exp/exp5_synthetic_comparison.py
```

## Data Notes
- Morpho GraphQL endpoint: https://blue-api.morpho.org/graphql
- Markets fetched by UUID (see src/data/usdc_universes.py)
- If GraphQL is unavailable, a synthetic panel is generated automatically with documented assumptions
- No raw market data is committed to git (see .gitignore)

## Test Suite
126 tests across 5 test files. All must pass before committing.
Run: `pytest tests/ -v`

## External Yield Assumption
Paper does not specify r. Implemented as r=0. Users should sensitivity-test this assumption.

## APY Convention
Daily return = (annualized_objective / 365) / capital
Cumulative APY = ((1 + daily_return)^365 − 1) approximation
