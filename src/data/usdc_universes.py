"""Fixed market universes for Morpho USDC and WETH backtests.

Market IDs and names are taken directly from the paper specification.
Note: The IDs provided in the paper are internal GUID-style identifiers;
the corresponding Morpho unique keys (hex strings) must be mapped appropriately.
These are the symbolic market references as stated in the paper.
"""

from typing import Any

# ASSUMPTION: Market IDs as specified in the paper (GUID format from paper).
# The actual Morpho on-chain unique keys (keccak256 hashes) differ.
# We use the paper's GUIDs as market identifiers throughout, and attempt to
# query by them; if unavailable, synthetic fallback data is used.

# Prime-inspired universe (3 markets, paper Section 5)
USDC_PRIME_MARKETS: list[dict[str, Any]] = [
    {
        "market_id": "4f598145-0188-44dc-9e18-38a2817020a1",
        "market_name": "USDC/cbBTC",
        "collateral": "cbBTC",
        "loan_asset": "USDC",
    },
    {
        "market_id": "7ce50eac-4df6-440c-a374-a446e483669c",
        "market_name": "USDC/WBTC",
        "collateral": "WBTC",
        "loan_asset": "USDC",
    },
    {
        "market_id": "c9916204-db88-4ac0-999f-0bba63957dc4",
        "market_name": "USDC/wstETH",
        "collateral": "wstETH",
        "loan_asset": "USDC",
    },
]

# Core-inspired universe (10 markets, excluding Pendle PT-collateralized markets)
USDC_CORE_MARKETS: list[dict[str, Any]] = [
    {
        "market_id": "4f598145-0188-44dc-9e18-38a2817020a1",
        "market_name": "USDC/cbBTC",
        "collateral": "cbBTC",
        "loan_asset": "USDC",
    },
    {
        "market_id": "7ce50eac-4df6-440c-a374-a446e483669c",
        "market_name": "USDC/WBTC",
        "collateral": "WBTC",
        "loan_asset": "USDC",
    },
    {
        "market_id": "c9916204-db88-4ac0-999f-0bba63957dc4",
        "market_name": "USDC/wstETH",
        "collateral": "wstETH",
        "loan_asset": "USDC",
    },
    {
        "market_id": "5d492ce2-295a-47ac-bf20-843a2fa0bb49",
        "market_name": "USDC/AA_FalconXUSDC",
        "collateral": "AA_FalconXUSDC",
        "loan_asset": "USDC",
    },
    {
        "market_id": "2802d9a9-29b7-4202-8f40-38a44a395d4b",
        "market_name": "USDC/siUSD",
        "collateral": "siUSD",
        "loan_asset": "USDC",
    },
    {
        "market_id": "acaff9b4-7cbc-4251-9027-473a7ef9004d",
        "market_name": "USDC/stcUSD",
        "collateral": "stcUSD",
        "loan_asset": "USDC",
    },
    {
        "market_id": "7f9975ae-6f3c-4fa6-8f47-96bc9c88418b",
        "market_name": "USDC/LBTC",
        "collateral": "LBTC",
        "loan_asset": "USDC",
    },
    {
        "market_id": "f9973074-bebd-47c9-9f4f-69d681d888ec",
        "market_name": "USDC/weETH",
        "collateral": "weETH",
        "loan_asset": "USDC",
    },
    {
        "market_id": "7e34b818-199b-4cdf-b789-a89bedd288ac",
        "market_name": "USDC/tBTC",
        "collateral": "tBTC",
        "loan_asset": "USDC",
    },
    {
        "market_id": "60e7a954-0057-43e9-a190-f7ed73eeab4b",
        "market_name": "USDC/syrupUSDC",
        "collateral": "syrupUSDC",
        "loan_asset": "USDC",
    },
]

# WETH universe (4 largest markets by supplied liquidity as of 2026-01-01)
WETH_MARKETS: list[dict[str, Any]] = [
    {
        "market_id": "6becf9b4-3c85-40bf-9938-196812e034a3",
        "market_name": "WETH/wstETH",
        "collateral": "wstETH",
        "loan_asset": "WETH",
    },
    {
        "market_id": "1e21b2df-853b-4ed7-b26f-72f0feb1708f",
        "market_name": "WETH/weETH",
        "collateral": "weETH",
        "loan_asset": "WETH",
    },
    {
        "market_id": "9797d4d3-5c72-48b7-a87d-d720ef1a02b4",
        "market_name": "WETH/WBTC",
        "collateral": "WBTC",
        "loan_asset": "WETH",
    },
    {
        "market_id": "22f29890-ffb5-4bb3-bc9a-dfc1b2f103b4",
        "market_name": "WETH/cbBTC",
        "collateral": "cbBTC",
        "loan_asset": "WETH",
    },
]

# Benchmark market for USDC (most liquid, 100% passive allocation)
USDC_BENCHMARK_MARKET_ID = "4f598145-0188-44dc-9e18-38a2817020a1"
USDC_BENCHMARK_MARKET_NAME = "USDC/cbBTC"

# Morpho protocol constants (hardcoded per paper)
MORPHO_U_STAR: float = 0.9
MORPHO_K_D: float = 4.0
