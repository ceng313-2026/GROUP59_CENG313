"""Feature engineering for the proposed solution (Assignment 2).

All new features are built only from information that is known on the decision
day: the return of day t is `forward_returns` of day t-1, so every feature uses
`shift(1)` before any rolling window. This is the same information the
competition API provides as `lagged_forward_returns`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import ID_COL

TRADING_DAYS_PER_YEAR = 252
LAG_PREFIX = "LAG_"


def add_lagged_return_features(
    df: pd.DataFrame,
    windows: tuple[int, ...] = (5, 21, 63),
    ewma_halflife: int = 21,
) -> tuple[pd.DataFrame, list[str]]:
    """Add momentum and volatility features computed from past returns.

    The frame must contain every day in time order (compute the features on the
    full `train.csv` before dropping or splitting rows, so that early windows have
    enough history).

    Returns the extended frame and the names of the new columns.
    """
    out = df.sort_values(ID_COL).copy()
    past_ret = out["forward_returns"].shift(1)
    past_excess = out["market_forward_excess_returns"].shift(1)

    new = {
        f"{LAG_PREFIX}ret_1": past_ret,
        f"{LAG_PREFIX}excess_1": past_excess,
    }
    for w in windows:
        new[f"{LAG_PREFIX}mom_{w}"] = past_ret.rolling(w, min_periods=w).sum()
        new[f"{LAG_PREFIX}vol_{w}"] = past_ret.rolling(w, min_periods=w).std() * np.sqrt(TRADING_DAYS_PER_YEAR)
    new[f"{LAG_PREFIX}vol_ewma"] = (
        past_ret.pow(2).ewm(halflife=ewma_halflife, min_periods=ewma_halflife).mean().pow(0.5)
        * np.sqrt(TRADING_DAYS_PER_YEAR)
    )
    new[f"{LAG_PREFIX}vol_ratio"] = new[f"{LAG_PREFIX}vol_{windows[0]}"] / new[f"{LAG_PREFIX}vol_{windows[-1]}"]

    new_df = pd.DataFrame(new, index=out.index)
    return pd.concat([out, new_df], axis=1), list(new_df.columns)


def drop_identical_features(df: pd.DataFrame, features: list[str]) -> list[str]:
    """Remove features that are exact copies of an earlier feature (e.g. D2 = D1)."""
    kept: list[str] = []
    for f in features:
        if not any(df[f].equals(df[k]) for k in kept):
            kept.append(f)
    return kept


def realised_volatility(returns: pd.Series, window: int = 21) -> pd.Series:
    """Annualised volatility of the *next* `window` days (the quantity a forecast should predict)."""
    future_std = returns[::-1].rolling(window, min_periods=window).std()[::-1]
    return future_std * np.sqrt(TRADING_DAYS_PER_YEAR)