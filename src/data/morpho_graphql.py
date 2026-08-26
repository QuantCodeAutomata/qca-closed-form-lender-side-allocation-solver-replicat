"""Morpho Blue GraphQL data fetcher.

Fetches historical market snapshots from Morpho's GraphQL API.
Falls back to synthetic data if the API is unavailable or returns empty results.
"""

import logging
import time
from typing import Any

import numpy as np
import pandas as pd
import requests

logger = logging.getLogger(__name__)

GRAPHQL_URL = "https://blue-api.morpho.org/graphql"


class MorphoGraphQLClient:
    """Client for fetching Morpho Blue market data via GraphQL."""

    def __init__(
        self,
        url: str = GRAPHQL_URL,
        max_retries: int = 3,
        backoff: float = 2.0,
        timeout: int = 30,
    ) -> None:
        self.url = url
        self.max_retries = max_retries
        self.backoff = backoff
        self.timeout = timeout
        self.logger = logging.getLogger(__name__)

    def _query(self, query: str, variables: dict[str, Any]) -> dict[str, Any]:
        """Execute a GraphQL query with retry logic."""
        for attempt in range(self.max_retries):
            try:
                resp = requests.post(
                    self.url,
                    json={"query": query, "variables": variables},
                    timeout=self.timeout,
                    headers={"Content-Type": "application/json"},
                )
                resp.raise_for_status()
                data = resp.json()
                if "errors" in data:
                    raise ValueError(f"GraphQL errors: {data['errors']}")
                return data
            except Exception as e:
                if attempt < self.max_retries - 1:
                    wait = self.backoff * (2 ** attempt)
                    self.logger.warning(f"Query attempt {attempt+1} failed: {e}. Retrying in {wait:.1f}s")
                    time.sleep(wait)
                else:
                    raise

    def fetch_market_state(self, market_id: str, market_name: str) -> dict[str, Any] | None:
        """Fetch current state for a single Morpho market.

        Args:
            market_id: Morpho market unique key (hex string).
            market_name: Human-readable name.

        Returns:
            Dict with supply_assets, borrow_assets, rate_at_target, utilization,
            or None on failure.
        """
        query = """
        query MarketState($uniqueKey: String!) {
          marketByUniqueKey(uniqueKey: $uniqueKey) {
            uniqueKey
            loanAsset { symbol decimals }
            collateralAsset { symbol }
            state {
              timestamp
              supplyAssets
              borrowAssets
              rateAtTarget
              utilization
              supplyApy
              borrowApy
            }
          }
        }
        """
        try:
            result = self._query(query, {"uniqueKey": market_id})
            market_data = result.get("data", {}).get("marketByUniqueKey")
            if not market_data:
                return None
            state = market_data.get("state", {})
            if not state:
                return None
            decimals = int(market_data.get("loanAsset", {}).get("decimals", 6))
            scale = 10 ** decimals
            return {
                "market_id": market_id,
                "market_name": market_name,
                "timestamp": state.get("timestamp"),
                "supply_assets": float(state.get("supplyAssets") or 0) / scale,
                "borrow_assets": float(state.get("borrowAssets") or 0) / scale,
                "rate_at_target": float(state.get("rateAtTarget") or 0),
                "utilization": float(state.get("utilization") or 0),
                "supply_apy": float(state.get("supplyApy") or 0),
                "borrow_apy": float(state.get("borrowApy") or 0),
            }
        except Exception as e:
            self.logger.warning(f"Failed to fetch state for {market_name} ({market_id}): {e}")
            return None

    def fetch_market_daily_history(
        self,
        market_id: str,
        market_name: str,
        start_date: str,
        end_date: str,
    ) -> pd.DataFrame:
        """Fetch daily historical snapshots for a Morpho market.

        Queries the historical daily APY endpoint. Falls back gracefully.

        Args:
            market_id: Market unique key.
            market_name: Human-readable name.
            start_date: Start date string "YYYY-MM-DD".
            end_date: End date string "YYYY-MM-DD".

        Returns:
            DataFrame with daily rows and columns:
            [market_id, market_name, date, supply_assets, borrow_assets,
             rate_at_target, utilization, supply_apy, borrow_apy]
        """
        import datetime

        start_ts = int(datetime.datetime.fromisoformat(start_date).timestamp())
        end_ts = int(datetime.datetime.fromisoformat(end_date + "T23:59:59").timestamp())

        query = """
        query MarketHistory($uniqueKey: String!, $startTimestamp: BigInt!, $endTimestamp: BigInt!) {
          marketByUniqueKey(uniqueKey: $uniqueKey) {
            uniqueKey
            loanAsset { symbol decimals }
            collateralAsset { symbol }
            historicalState {
              dailyApys(startTimestamp: $startTimestamp, endTimestamp: $endTimestamp) {
                timestamp
                supplyApy
                borrowApy
                avgBorrowApy
              }
            }
            state {
              supplyAssets
              borrowAssets
              rateAtTarget
              utilization
            }
          }
        }
        """
        try:
            result = self._query(query, {
                "uniqueKey": market_id,
                "startTimestamp": start_ts,
                "endTimestamp": end_ts,
            })
            market_data = result.get("data", {}).get("marketByUniqueKey")
            if not market_data:
                return pd.DataFrame()

            decimals = int(market_data.get("loanAsset", {}).get("decimals", 6))
            scale = 10 ** decimals
            state = market_data.get("state", {})
            supply_assets = float(state.get("supplyAssets") or 0) / scale
            borrow_assets = float(state.get("borrowAssets") or 0) / scale
            rate_at_target = float(state.get("rateAtTarget") or 0)
            utilization = float(state.get("utilization") or 0)

            hist = market_data.get("historicalState", {}).get("dailyApys", [])
            rows = []
            for entry in hist:
                ts = int(entry.get("timestamp", 0))
                date = pd.Timestamp(ts, unit="s", tz="UTC").date()
                rows.append({
                    "market_id": market_id,
                    "market_name": market_name,
                    "date": pd.Timestamp(date),
                    "supply_assets": supply_assets,
                    "borrow_assets": borrow_assets,
                    "rate_at_target": rate_at_target,
                    "utilization": utilization,
                    "supply_apy": float(entry.get("supplyApy") or 0),
                    "borrow_apy": float(entry.get("borrowApy") or 0),
                })
            return pd.DataFrame(rows) if rows else pd.DataFrame()

        except Exception as e:
            self.logger.warning(f"Failed to fetch history for {market_name}: {e}")
            return pd.DataFrame()


def generate_synthetic_market_data(
    markets: list[dict[str, Any]],
    start_date: str,
    end_date: str,
    base_supply: float = 1e8,
    base_utilization: float = 0.88,
    base_rate_target: float = 0.05,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate realistic synthetic Morpho market data for testing.

    Creates a daily panel mimicking observed Morpho USDC/WETH market dynamics:
    - Supply assets ~ 1e8 USDC with mild trending
    - Utilization ~ 88% with small noise
    - Rate at target ~ 5% APY with small perturbations

    NOTE: This is a synthetic fallback for reproducible testing; it does NOT
    represent actual Morpho market data.

    Args:
        markets: List of market dicts with keys {market_id, market_name}.
        start_date: Start date "YYYY-MM-DD".
        end_date: End date "YYYY-MM-DD".
        base_supply: Base supply level (varies per market by index).
        base_utilization: Base utilization level.
        base_rate_target: Base target rate (annualized decimal).
        seed: Random seed for reproducibility.

    Returns:
        Daily panel DataFrame with all markets.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=start_date, end=end_date, freq="D")

    rows = []
    for i, mkt in enumerate(markets):
        # Per-market variation in base parameters
        mkt_supply = base_supply * (0.5 + 1.0 * (i / max(len(markets) - 1, 1)))
        mkt_util = min(base_utilization + 0.02 * (i % 3 - 1), 0.98)
        mkt_rate = base_rate_target * (0.8 + 0.4 * rng.random())

        for j, date in enumerate(dates):
            # Small random walk on supply, utilization, and rate
            supply = mkt_supply * (1 + 0.01 * rng.standard_normal())
            util = float(np.clip(mkt_util + 0.01 * rng.standard_normal(), 0.5, 0.99))
            rate = float(max(mkt_rate * (1 + 0.05 * rng.standard_normal()), 0.001))
            borrow = supply * util

            supply_apy = util * rate
            rows.append({
                "market_id": mkt["market_id"],
                "market_name": mkt["market_name"],
                "date": date,
                "supply_assets": supply,
                "borrow_assets": borrow,
                "rate_at_target": rate,
                "utilization": util,
                "supply_apy": supply_apy,
                "borrow_apy": rate,
            })

    return pd.DataFrame(rows)


def fetch_or_generate_panel(
    markets: list[dict[str, Any]],
    start_date: str,
    end_date: str,
    client: MorphoGraphQLClient | None = None,
    use_synthetic_fallback: bool = True,
    **synthetic_kwargs: Any,
) -> pd.DataFrame:
    """Fetch market data from GraphQL or generate synthetic fallback.

    Tries to fetch real data for each market; if all fetches fail or return
    empty, falls back to synthetic data generation.

    Args:
        markets: List of {market_id, market_name} dicts.
        start_date: Start date "YYYY-MM-DD".
        end_date: End date "YYYY-MM-DD".
        client: MorphoGraphQLClient instance. Created if None.
        use_synthetic_fallback: Whether to generate synthetic data on failure.
        **synthetic_kwargs: Additional kwargs passed to generate_synthetic_market_data.

    Returns:
        Daily panel DataFrame.
    """
    if client is None:
        client = MorphoGraphQLClient()

    all_frames = []
    for mkt in markets:
        df = client.fetch_market_daily_history(
            mkt["market_id"], mkt["market_name"], start_date, end_date
        )
        if not df.empty:
            all_frames.append(df)
        else:
            logger.info(f"No data returned for {mkt['market_name']}; will use synthetic.")

    if all_frames:
        panel = pd.concat(all_frames, ignore_index=True)
        # Validate data
        panel = _validate_panel(panel)
        if not panel.empty:
            logger.info(f"Fetched real data: {len(panel)} rows for {len(all_frames)} markets.")
            return panel

    if use_synthetic_fallback:
        logger.warning(
            "Real data unavailable or invalid. Generating synthetic panel for reproducibility. "
            "ASSUMPTION: synthetic data, not actual Morpho market observations."
        )
        return generate_synthetic_market_data(markets, start_date, end_date, **synthetic_kwargs)

    return pd.DataFrame()


def _validate_panel(panel: pd.DataFrame) -> pd.DataFrame:
    """Basic validation of the market data panel.

    Checks: supply_assets > borrow_assets > 0, rates >= 0,
    no duplicate (market_id, date) rows.

    Args:
        panel: Raw panel DataFrame.

    Returns:
        Validated (potentially filtered) panel.
    """
    if panel.empty:
        return panel

    n_before = len(panel)
    # Remove rows where borrow > supply (infeasible utilization)
    mask = (
        (panel["supply_assets"] > 0)
        & (panel["borrow_assets"] > 0)
        & (panel["borrow_assets"] <= panel["supply_assets"])
        & (panel["rate_at_target"] >= 0)
    )
    panel = panel[mask].copy()
    n_after = len(panel)
    if n_before > n_after:
        logger.warning(f"Removed {n_before - n_after} rows failing validation checks.")

    if "date" in panel.columns:
        panel = panel.drop_duplicates(subset=["market_id", "date"], keep="last")

    return panel
