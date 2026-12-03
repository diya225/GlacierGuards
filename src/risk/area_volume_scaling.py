"""Lake volume from area with two published power laws (area km2 -> volume km3), reported as a range.

Coefficients come from configs/pipeline.yaml (volume_scaling). Units still need checking against the original
papers. Volume is a function of area only, so it carries no information beyond area.
"""
from __future__ import annotations

import numpy as np


def volume_range_km3(area_km2, cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """(low, high) volume in km3 across the configured relations."""
    a = np.asarray(area_km2, float)
    v = np.stack([r["coefficient"] * a ** r["exponent"] for r in cfg.values()])
    return v.min(axis=0), v.max(axis=0)
