"""Composite susceptibility score for one moraine-dammed lake (docs/MILESTONES_7_TO_END.md, section 4.1).

It scores how unusual a lake's recent behaviour is against its own earlier years. It does not predict a dam
failure or a date. Every step uses past data only; the noise floors, track offsets and CUSUM baseline come from
the baseline window (the first `baseline_years` of the series).

Input columns: date, area_km2; optional gap_m (horizontal freeboard gap), track (Sentinel-1 relative orbit).

Choices the milestone text left open, fixed here:
  * the SD floor of a RATE is (scene-to-scene noise) / (window length in years);
  * the seasonal baseline is every earlier-year rate within +- season_halfwidth_days of the same day of year;
  * volume change is the rate of log volume, averaged over the two scaling relations.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.risk.trend_stats import rolling_sen_slope

COMPONENTS = ("area_growth", "freeboard", "volume")


def scene_noise(dates: pd.Series, v: pd.Series, max_gap_days: int = 15) -> float:
    """Robust (MAD) spread of changes between scenes at most max_gap_days apart."""
    d = v.diff()[dates.diff().dt.days <= max_gap_days].dropna()
    return float(1.4826 * np.median(np.abs(d - d.median()))) if len(d) else np.nan


def remove_track_offsets(df: pd.DataFrame, base: pd.Series, col: str) -> pd.Series:
    """Subtract each orbit track's typical offset from the local (31-day) median, estimated on the baseline only."""
    s = df.set_index("date")[col]
    resid = df[col] - s.rolling("31D", center=True, min_periods=3).median().to_numpy()
    offsets = resid[base].groupby(df.loc[base, "track"]).median()
    return df[col] - df["track"].map(offsets).fillna(0.0)


def seasonal_z(dates: pd.Series, rate: np.ndarray, sd_floor: float, halfwidth_days: int,
               min_years: int) -> tuple[np.ndarray, np.ndarray]:
    """z of each rate against the same season of PREVIOUS years; all earlier rates (low confidence) if too few years."""
    doy, year = dates.dt.day_of_year.to_numpy(), dates.dt.year.to_numpy()
    z, low = np.full(len(rate), np.nan), np.zeros(len(rate), bool)
    for i in range(len(rate)):
        if not np.isfinite(rate[i]):
            continue
        earlier = (year < year[i]) & np.isfinite(rate)
        sep = np.abs(doy - doy[i])
        ref = earlier & (np.minimum(sep, 365 - sep) <= halfwidth_days)
        if len(np.unique(year[ref])) < min_years:
            ref, low[i] = earlier, True
        if ref.sum() < 3:
            continue
        sd = np.nanmax([np.std(rate[ref], ddof=1), sd_floor])
        z[i] = (rate[i] - rate[ref].mean()) / sd
    return z, low


def ewma(dates: pd.Series, x: np.ndarray, lam: float, ref_days: float) -> np.ndarray:
    """Time-aware EWMA: lambda_eff = 1 - (1 - lambda) ** (dt / ref_days)."""
    out, state, last = np.full(len(x), np.nan), np.nan, None
    for i, (t, v) in enumerate(zip(dates, x)):
        if not np.isfinite(v):
            continue
        state = v if last is None else state + (1 - (1 - lam) ** ((t - last).days / ref_days)) * (v - state)
        out[i], last = state, t
    return out


def cusum(x: np.ndarray, mu0: float, sigma0: float, k: float, h: float,
          active: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One-sided CUSUM over the active (post-baseline) scenes; alert when S > h, then reset."""
    s, out, alert = 0.0, np.full(len(x), np.nan), np.zeros(len(x), bool)
    for i, v in enumerate(x):
        if not active[i] or not np.isfinite(v):
            continue
        s = max(0.0, s + (v - mu0) / sigma0 - k)
        out[i] = s
        if s > h:
            alert[i], s = True, 0.0
    return out, alert


def risk_series(df: pd.DataFrame, risk_cfg: dict, volume_cfg: dict, has_outlet_channel: bool) -> pd.DataFrame:
    """Score one lake. Returns the input dates with z-scores, composite, EWMA, CUSUM, alert and components used."""
    c = risk_cfg
    df = df.sort_values("date").reset_index(drop=True).copy()
    dates = df["date"]
    base = dates < dates.iloc[0] + pd.DateOffset(years=c["baseline_years"])
    area = remove_track_offsets(df, base, "area_km2") if "track" in df else df["area_km2"]
    area = area.rolling(c["median_scenes"], min_periods=1).median()
    noise = scene_noise(dates[base], df["area_km2"][base])
    window, years = c["growth_window_days"], c["growth_window_days"] / 365.25

    def z_of(rate, floor):
        return seasonal_z(dates, rate, floor, c["season_halfwidth_days"], c["season_min_years"])

    z = {}
    span = c["growth_min_span_days"]
    z["area_growth"], low = z_of(rolling_sen_slope(dates, area, window, c["growth_min_obs"], span), noise / years)

    # log volume = log(coefficient) + exponent * log(area), so its rate does not depend on the coefficient
    exponent = np.mean([r["exponent"] for r in volume_cfg.values()])
    log_v = exponent * np.log(area.where(area > 0))
    z["volume"], _ = z_of(rolling_sen_slope(dates, log_v, window, c["growth_min_obs"], span),
                          exponent * noise / np.median(area[base]) / years)

    z["freeboard"] = np.full(len(df), np.nan)
    if "gap_m" in df and df["gap_m"].notna().any():
        gap = df["gap_m"].rolling(c["median_scenes"], min_periods=1).median().where(df["gap_m"].notna())
        decline = -rolling_sen_slope(dates, gap, c["trend_window_days"], c["trend_min_obs"])  # shrinking gap = positive
        floor = max(np.nan_to_num(scene_noise(dates[base], df["gap_m"][base])), c["gap_noise_floor_m"])
        z["freeboard"], _ = z_of(decline, floor / (c["trend_window_days"] / 365.25))

    weights = c["outlet_lake_fallback" if has_outlet_channel else "weights"]
    zm = np.column_stack([z[k] for k in COMPONENTS])
    w = np.where(np.isfinite(zm), [weights[k] for k in COMPONENTS], 0.0)
    total = w.sum(axis=1)
    composite = np.divide((w * np.nan_to_num(zm)).sum(axis=1), total, out=np.full(len(df), np.nan), where=total > 0)
    used = ["+".join(k for k, wk in zip(COMPONENTS, row) if wk > 0) for row in w]

    ref = composite[base.to_numpy() & np.isfinite(composite)]
    if len(ref) >= c["cusum"]["min_baseline_obs"]:
        mu0, sigma0 = float(ref.mean()), float(max(ref.std(ddof=1), c["cusum"]["sigma0_floor"]))
    else:
        mu0, sigma0 = 0.0, 1.0  # too little baseline: nominal z-score units
    s, alert = cusum(composite, mu0, sigma0, c["cusum"]["k_sigma"], c["cusum"]["h_sigma"], (~base).to_numpy())

    return pd.DataFrame({
        "date": dates, "z_area": z["area_growth"], "z_freeboard": z["freeboard"], "z_volume": z["volume"],
        "composite": composite, "ewma": ewma(dates, composite, c["ewma_lambda"], c["ewma_ref_days"]),
        "cusum": s, "alert": alert, "components_used": used, "low_confidence": low,
        "in_baseline": base.to_numpy(), "cusum_baseline_nominal": len(ref) < c["cusum"]["min_baseline_obs"],
    })
