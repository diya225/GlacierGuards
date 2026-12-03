"""Trends on irregularly dated series. Everything is trailing (no look-ahead)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pymannkendall as mk
from scipy.stats import theilslopes


def _years(dates: pd.Series) -> np.ndarray:
    return (dates - pd.Timestamp("2000-01-01")).dt.total_seconds().to_numpy() / (365.25 * 86400)


def rolling_sen_slope(dates: pd.Series, values: pd.Series, window_days: int, min_obs: int,
                      min_span_days: float = 0) -> np.ndarray:
    """Sen's slope per YEAR over the window ending at each date; NaN with fewer than min_obs values, or when they
    cover less than min_span_days (a slope over a few early-season weeks is mostly noise)."""
    t, v = _years(dates), values.to_numpy(float)
    out = np.full(len(v), np.nan)
    for i in range(len(v)):
        w = (dates > dates.iloc[i] - pd.Timedelta(days=window_days)).to_numpy() & (np.arange(len(v)) <= i) & np.isfinite(v)
        if np.isfinite(v[i]) and w.sum() >= min_obs and np.ptp(t[w]) * 365.25 >= min_span_days:
            out[i] = theilslopes(v[w], t[w])[0]
    return out


def rolling_mann_kendall(dates: pd.Series, values: pd.Series, window_days: int, min_obs: int) -> pd.DataFrame:
    """Mann-Kendall p-value and Kendall's tau over the trailing window, plus Sen's slope per year."""
    v = values.to_numpy(float)
    p, tau = np.full(len(v), np.nan), np.full(len(v), np.nan)
    for i in range(len(v)):
        w = (dates > dates.iloc[i] - pd.Timedelta(days=window_days)).to_numpy() & (np.arange(len(v)) <= i) & np.isfinite(v)
        if np.isfinite(v[i]) and w.sum() >= min_obs:
            res = mk.original_test(v[w])
            p[i], tau[i] = res.p, res.Tau
    return pd.DataFrame({"mk_p": p, "mk_tau": tau,
                         "sen_slope_per_year": rolling_sen_slope(dates, values, window_days, min_obs)},
                        index=values.index)
