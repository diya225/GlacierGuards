"""Freeboard proxies for one date, from a predicted lake mask, the moraine crest points and the DEM.

horizontal gap    : shortest distance from the lake shoreline to any crest point (m). Primary proxy.
vertical freeboard: lowest crest elevation minus the median DEM elevation along the shoreline (m). Secondary,
                    and not defined for a lake with an outlet channel.
Both are relative trends from a 30 m DEM, not safety margins. All inputs must share one projected grid (metres).
"""
from __future__ import annotations

import numpy as np
from affine import Affine
from scipy import ndimage as ndi

MIN_COMPONENT_PX = 10  # smaller blobs are noise, not the lake


def lake_component(mask: np.ndarray, roi: np.ndarray, transform: Affine, centre_xy: tuple[float, float],
                   min_px: int = MIN_COMPONENT_PX) -> np.ndarray:
    """The connected water body inside the ROI that lies nearest the lake centre (all False if none)."""
    labels, n = ndi.label(mask & roi, structure=np.ones((3, 3)))
    if n == 0:
        return np.zeros(mask.shape, bool)
    col, row = ~transform * centre_xy
    best, best_d = 0, np.inf
    for k in range(1, n + 1):
        r, c = np.nonzero(labels == k)
        if r.size < min_px:
            continue
        d = np.min((r + 0.5 - row) ** 2 + (c + 0.5 - col) ** 2)
        if d < best_d:
            best, best_d = k, d
    return labels == best if best else np.zeros(mask.shape, bool)


def freeboard(mask: np.ndarray, roi: np.ndarray, dem: np.ndarray, transform: Affine,
              centre_xy: tuple[float, float], crest_xy: np.ndarray, crest_elev_m: np.ndarray,
              has_outlet_channel: bool) -> dict:
    """Return horizontal_gap_m and vertical_freeboard_m (NaN when they cannot be measured)."""
    out = {"horizontal_gap_m": np.nan, "vertical_freeboard_m": np.nan}
    lake = lake_component(mask.astype(bool), roi.astype(bool), transform, centre_xy)
    crest_xy = np.asarray(crest_xy, float).reshape(-1, 2)
    if not lake.any() or not len(crest_xy):
        return out
    shore = lake & ~ndi.binary_erosion(lake)
    r, c = np.nonzero(shore)
    x, y = transform * (c + 0.5, r + 0.5)
    out["horizontal_gap_m"] = float(np.min(np.hypot(x[:, None] - crest_xy[:, 0], y[:, None] - crest_xy[:, 1])))
    if not has_outlet_channel:
        level = np.nanmedian(dem[shore])
        out["vertical_freeboard_m"] = float(np.min(crest_elev_m) - level)
    return out
