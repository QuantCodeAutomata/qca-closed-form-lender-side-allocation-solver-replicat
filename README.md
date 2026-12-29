# Closed-Form Lender-Side Allocation Solver Replication

A Python implementation and empirical replication of the lender-side capital allocation framework for DeFi lending markets (Morpho protocol). The solver maximises yield by solving a constrained nonlinear portfolio problem across multiple lending markets with linear, kinked, and adaptive interest-rate models.

## Overview

This repository implements and validates five experiments:

| Experiment | Description |
|-----------|-------------|
| **exp_1** | Solver validation — linear, kinked, and adaptive closed-form allocators |
| **exp_2** | Kink non-optimality numerical verification |
| **exp_3** | Morpho USDC backtest (prime-inspired 3-market & core-inspired 10-market universes) |
| **exp_4** | Morpho WETH appendix backtest (4 largest WETH markets) |
| **exp_5** | Synthetic nonconvex comparison: closed-form vs single-start vs multi-start SLSQP |

## Repository Structure

```
.
├── src/
│   ├── models/
│   │   └── interest_rate_models.py   # LinearMarket, KinkedMarket dataclasses
│   ├── solvers/
│   │   ├── linear_solver.py          # Cardano-based closed-form linear solver
│   │   ├── kinked_solver.py          # Regime-enumeration kinked solver
│   │   └── adaptive_wrapper.py       # Adaptive→kinked reparameterisation (Eq. 18)
│   ├── utils/
│   │   ├── cardano.py                # Cardano's formula (real-root extraction)
│   │   └── rootfinding.py            # Brent's method wrapper for λ-solve
│   ├── data/
│   │   ├── morpho_graphql.py         # Morpho GraphQL data fetcher
│   │   └── usdc_universes.py         # Fixed USDC & WETH market universe lists
│   ├── analysis/
│   │   └── kink_checks.py            # Kink non-optimality theorem checks (exp_2)
│   ├── features/
│   │   └── smoothing.py              # One-day trailing moving averages
│   ├── backtests/
│   │   └── usdc_backtest.py          # Daily rebalancing backtest engine
│   └── reporting/
│       └── plots.py                  # Matplotlib/Seaborn visualisations
├── exp/
│   ├── exp1_solver_validation.py     # Exp 1: solver correctness verification
│   ├── exp2_kink_nonoptimality.py    # Exp 2: kink non-optimality grid sweep
│   ├── exp3_usdc_backtest.py         # Exp 3: USDC prime & core backtests
│   ├── exp4_weth_backtest.py         # Exp 4: WETH four-market backtest
│   └── exp5_synthetic_comparison.py  # Exp 5: solver APY/runtime comparison
├── tests/
│   ├── test_linear_solver.py
│   ├── test_kinked_solver.py
│   ├── test_kkt_conditions.py
│   ├── test_kink_checks.py
│   └── test_synthetic_comparison.py
├── configs/
│   ├── usdc_prime_lowcap.yaml
│   ├── usdc_prime_highcap.yaml
│   ├── usdc_core_lowcap.yaml
│   └── usdc_core_highcap.yaml
├── data/                             # Raw & processed data (not committed)
├── results/
│   └── RESULTS.md                    # Experiment metrics and findings
├── requirements.txt
└── .gitignore
```

## Mathematical Framework

The core optimisation problem (paper Eq. 1):

```
max   x₀·r + Σᵢ xᵢ·sᵢ(B̄ᵢ/(S̄ᵢ+xᵢ))
s.t.  x₀ + Σᵢ xᵢ = ξ,   x₀ ≥ 0,   xᵢᵐⁱⁿ ≤ xᵢ ≤ xᵢᵐᵃˣ
```

where `sᵢ(u) = u·bᵢ(u)` is the supply rate and `bᵢ(u)` is the market's borrow curve.

**Adaptive → Kinked reparameterisation (Eq. 18):**
```
r_base   = r_target / k_d
r_slope1 = r_target·(1 − 1/k_d)
r_slope2 = r_target·(k_d − 1)
u* = 0.9,  k_d = 4
```

## Quick Start

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run tests

```bash
python -m pytest tests/ -v
```

### Run experiments

```bash
# Exp 1 – solver validation
python exp/exp1_solver_validation.py

# Exp 2 – kink non-optimality
python exp/exp2_kink_nonoptimality.py

# Exp 3 – USDC backtest (requires MORPHO_API or falls back to synthetic)
python exp/exp3_usdc_backtest.py

# Exp 4 – WETH backtest
python exp/exp4_weth_backtest.py

# Exp 5 – synthetic solver comparison
python exp/exp5_synthetic_comparison.py
```

Results are saved to `results/`.

## Key Findings (Summary)

See [`results/RESULTS.md`](results/RESULTS.md) for full tables. Highlights:

- **Exp 1**: All three solver variants (linear, kinked, adaptive) satisfy budget constraints to `< 1e-8` relative error; KKT conditions confirmed.
- **Exp 2**: Under the slope condition `r_slope2/(1−u*) > r_slope1/u*`, the threshold interval `[λ₁, λ₂]` is empty in 100% of grid cases, confirming kink non-optimality.
- **Exp 3 USDC**: Core-inspired 10-market portfolio outperforms prime-inspired 3-market universe; APY declines sharply from low-cap to high-cap (lender dilution effect confirmed).
- **Exp 4 WETH**: WETH/wstETH and WETH/weETH absorb the largest budget share as size increases.
- **Exp 5**: Closed-form solver achieves the best APY (4.60%) vs multi-start SLSQP (4.60%) vs single-start SLSQP (4.26%), with all methods completing in < 0.05 s.

## Configuration

Each backtest has a YAML config in `configs/`:

```yaml
# configs/usdc_core_lowcap.yaml
universe: core
budget: 100000
r_external: 0.0
x_min: 0
x_max: budget
u_star: 0.9
k_d: 4
start_date: "2026-01-01"
end_date: "2026-04-01"
```

## Data Source

Morpho protocol data is fetched via GraphQL from `https://blue-api.morpho.org/graphql`.
Set the environment variable `MORPHO_API` if the endpoint requires authentication.
Market data is **not committed** to this repository; it is downloaded at runtime and cached locally.

## Assumptions and Implementation Notes

1. **External yield `r`**: Set to `0.0` for all runs (conservative baseline). Sensitivity runs with `r = 0.03` are noted in RESULTS.md.
2. **APY convention**: Daily return = one-day interest / start-of-day capital (annualised objective / 365), compounded across days.
3. **Market bounds**: `x_min = 0`, `x_max = ξ` (paper does not specify tighter per-market bounds).
4. **Smoothing**: One-day trailing moving averages of `S̄ᵢ`, `B̄ᵢ`, `r_target` (no look-ahead).
5. **Missing data**: Logged and excluded from affected decision dates (no silent imputation).
6. **Synthetic budget (exp_5)**: `ξ = 300` inferred from Table 6 allocation sums in the paper.

## License

Research replication. Not investment advice.

---

<!-- qca-links:start -->
**Verdict:** partially reproduced ([full report](https://qca.limex.pro/file/01a03ca8-3cb5-7702-9000-4ce164da4b29--capital-allocation-on-decentralized-lending-platforms)) · **Paper:** [arXiv:2608.24206](https://arxiv.org/abs/2608.24206v1) · **More:** [Quant Finance Papers with Code](https://github.com/QuantCodeAutomata/quant-finance-papers-with-code)
<!-- qca-links:end -->

Generated by [QuantCode Automata](https://qca.limex.pro).
