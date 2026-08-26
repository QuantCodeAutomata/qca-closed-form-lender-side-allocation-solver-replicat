"""Trailing moving average feature computation for backtest inputs.

Implements one-day trailing moving averages as described in the paper,
ensuring no look-ahead bias in daily optimizer inputs.
"""

import logging
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def compute_trailing_ma(
    df: pd.DataFrame,
    value_cols: list[str],
    window_days: int = 1,
    date_col: str = "date",
    group_col: str = "market_id",
) -> pd.DataFrame:
    """Compute trailing moving averages for specified columns, grouped by market.

    A window of 1 means the value itself (same as no smoothing for daily data).
    A window of N uses the rolling mean of the last N daily observations.

    Args:
        df: Panel DataFrame with date and market_id columns.
        value_cols: Columns to smooth.
        window_days: Rolling window size (default 1 = trailing 1-day = same-day value).
        date_col: Column name for dates.
        group_col: Column name for market grouping.

    Returns:
        DataFrame with additional columns {col}_ma{window_days} for each value_col.
    """
    df = df.sort_values([group_col, date_col]).copy()
    for col in value_cols:
        if col not in df.columns:
            logger.warning(f"Column '{col}' not in DataFrame; skipping smoothing.")
            continue
        df[f"{col}_ma{window_days}"] = df.groupby(group_col)[col].transform(
            lambda x: x.rolling(window=max(1, window_days), min_periods=1).mean()
        )
    return df


def prepare_daily_inputs(
    panel: pd.DataFrame,
    date: pd.Timestamp,
    markets: list[dict[str, Any]],
    window_days: int = 1,
    smoothed_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Extract optimizer inputs for a specific date from the panel.

    Uses trailing one-day moving averages ending at `date` for each market.
    Ensures no look-ahead bias: only data up to and including `date` is used.

    Args:
        panel: Daily market data panel with 'date', 'market_id' columns.
        date: Decision date (inclusive upper bound for data).
        markets: List of {market_id, market_name} dicts for the universe.
        window_days: Rolling window for smoothing (default 1).
        smoothed_cols: Columns to smooth (default: supply_assets, borrow_assets, rate_at_target).

    Returns:
        DataFrame with one row per market, columns: market_id, market_name, date,
        S_bar, B_bar, rate_at_target, utilization.
    """
    if smoothed_cols is None:
        smoothed_cols = ["supply_assets", "borrow_assets", "rate_at_target"]

    market_ids = [m["market_id"] for m in markets]
    market_name_map = {m["market_id"]: m["market_name"] for m in markets}

    # Filter to data up to and including date (trailing, no look-ahead)
    day_data = panel[
        (panel["date"] <= date) & (panel["market_id"].isin(market_ids))
    ].copy()

    if day_data.empty:
        logger.warning(f"No panel data available for date {date}.")
        return pd.DataFrame()

    # Compute rolling averages per market
    day_data = compute_trailing_ma(day_data, smoothed_cols, window_days=window_days)

    result_rows = []
    for mkt_id in market_ids:
        mkt_data = day_data[day_data["market_id"] == mkt_id].sort_values("date")
        if mkt_data.empty:
            logger.warning(f"No data for market {mkt_id} on or before {date}.")
            continue

        latest = mkt_data.iloc[-1]

        # Use smoothed values if available, else raw
        S_bar = float(
            latest.get(f"supply_assets_ma{window_days}", latest.get("supply_assets", np.nan))
        )
        B_bar = float(
            latest.get(f"borrow_assets_ma{window_days}", latest.get("borrow_assets", np.nan))
        )
        r_target = float(
            latest.get(f"rate_at_target_ma{window_days}", latest.get("rate_at_target", np.nan))
        )
        util = S_bar and B_bar / S_bar if S_bar > 0 else np.nan

        # Validate
        if np.isnan(S_bar) or np.isnan(B_bar) or np.isnan(r_target):
            logger.warning(f"NaN inputs for market {mkt_id} on {date}; skipping.")
            continue
        if S_bar <= 0 or B_bar <= 0:
            logger.warning(f"Non-positive supply/borrow for market {mkt_id} on {date}; skipping.")
            continue
        if B_bar > S_bar:
            logger.warning(
                f"B_bar={B_bar:.2f} > S_bar={S_bar:.2f} for market {mkt_id} on {date}; "
                "capping B_bar at S_bar * 0.99."
            )
            B_bar = S_bar * 0.99

        result_rows.append({
            "market_id": mkt_id,
            "market_name": market_name_map.get(mkt_id, mkt_id),
            "date": date,
            "S_bar": S_bar,
            "B_bar": B_bar,
            "rate_at_target": r_target,
            "utilization": B_bar / S_bar,
        })

    return pd.DataFrame(result_rows)
