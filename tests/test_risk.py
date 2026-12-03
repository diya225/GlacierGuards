"""Milestone 7 unit tests on synthetic data only."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from affine import Affine

from src.models.freeboard_index import freeboard
from src.risk.area_volume_scaling import volume_range_km3
from src.risk.risk_score import cusum, ewma, risk_series

CFG = yaml.safe_load(open(Path(__file__).resolve().parents[1] / "configs" / "pipeline.yaml", encoding="utf-8"))


def dates(years=range(2017, 2024)):
    return pd.Series([d for y in years for d in pd.date_range(f"{y}-06-01", f"{y}-10-30", freq="6D")])


def score(df, outlet=False):
    return risk_series(df, CFG["risk"], CFG["volume_scaling"], outlet)


def noisy(d, base=1.0, sd=0.01, seed=0):
    return base + np.random.default_rng(seed).normal(0, sd, len(d))


def test_flat_series_scores_near_zero_without_alerts():
    d = dates()
    r = score(pd.DataFrame({"date": d, "area_km2": noisy(d)}))
    assert abs(r["composite"].mean()) < 0.3
    assert r["alert"].sum() == 0


def test_new_growth_gives_positive_area_z():
    d = dates()
    area = noisy(d)
    last = (d.dt.year == 2023).to_numpy()
    area[last] += np.linspace(0, 0.5, last.sum())
    r = score(pd.DataFrame({"date": d, "area_km2": area}))
    assert r.loc[last, "z_area"].median() > 1
    assert r.loc[last, "alert"].any()


def test_missing_freeboard_renormalises_weights():
    d = dates()
    r = score(pd.DataFrame({"date": d, "area_km2": noisy(d)})).dropna(subset=["composite"])
    w = CFG["risk"]["weights"]
    expected = (w["area_growth"] * r["z_area"] + w["volume"] * r["z_volume"]) / (w["area_growth"] + w["volume"])
    assert set(r["components_used"]) == {"area_growth+volume"}
    np.testing.assert_allclose(r["composite"], expected)


@pytest.mark.parametrize("outlet,key", [(False, "weights"), (True, "outlet_lake_fallback")])
def test_weights_follow_outlet_flag(outlet, key):
    d = dates()
    df = pd.DataFrame({"date": d, "area_km2": noisy(d), "gap_m": noisy(d, 200, 5, 1)})
    r = score(df, outlet).dropna(subset=["z_area", "z_volume", "z_freeboard"])
    w = CFG["risk"][key]
    expected = sum(w[k] * r[c] for k, c in [("area_growth", "z_area"), ("freeboard", "z_freeboard"), ("volume", "z_volume")])
    assert len(r)
    np.testing.assert_allclose(r["composite"], expected / sum(w.values()))


def test_scores_do_not_use_future_data():
    d = dates()
    df = pd.DataFrame({"date": d, "area_km2": noisy(d), "track": np.where(np.arange(len(d)) % 2, 12, 48)})
    cut = (d < "2022-08-01").to_numpy()
    full, part = score(df), score(df[cut])
    np.testing.assert_allclose(full.loc[cut, "composite"], part["composite"])


def test_cusum_resets_after_alert():
    s, alert = cusum(np.full(10, 3.0), 0.0, 1.0, 0.5, 4.5, np.ones(10, bool))
    assert list(np.nonzero(alert)[0]) == [1, 3, 5, 7, 9]
    assert s[2] == pytest.approx(2.5)


def test_ewma_depends_on_time_step():
    d = pd.Series(pd.to_datetime(["2020-06-01", "2020-06-07", "2021-06-07"]))
    out = ewma(d, np.array([0.0, 1.0, 1.0]), 0.2, 6)
    assert out[1] == pytest.approx(0.2)
    assert out[2] == pytest.approx(1.0, abs=1e-5)


def test_volume_units():
    low, high = volume_range_km3(1.67, CFG["volume_scaling"])
    assert low == pytest.approx(0.0715, abs=0.001)
    assert high == pytest.approx(0.215, abs=0.002)


def test_freeboard_geometry():
    tr = Affine(10, 0, 0, 0, -10, 500)
    mask = np.zeros((50, 50), bool)
    mask[20:30, 20:30] = True
    dem = np.full((50, 50), 100.0)
    crest, elev = np.array([[355.0, 245.0], [400.0, 245.0]]), np.array([112.0, 108.0])
    args = (mask, np.ones_like(mask), dem, tr, (250.0, 250.0), crest, elev)
    out = freeboard(*args, has_outlet_channel=False)
    assert out["horizontal_gap_m"] == pytest.approx(60.0)
    assert out["vertical_freeboard_m"] == pytest.approx(8.0)
    assert np.isnan(freeboard(*args, has_outlet_channel=True)["vertical_freeboard_m"])
    empty = freeboard(np.zeros_like(mask), *args[1:], has_outlet_channel=False)
    assert np.isnan(empty["horizontal_gap_m"])
