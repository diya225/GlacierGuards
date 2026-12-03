"""Build data/risk/{lake}_risk.csv from a lake's area series, predicted masks, DEM and crest points.

Refuses to run until docs/PREREGISTRATION.md says "Status: FROZEN", so the success criterion is fixed first.

    python src/risk/run_risk.py --lake south_lhonak
    python src/risk/run_risk.py --lake south_lhonak --stack-subdir stacked_s1date
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import rasterio
import yaml
from pyproj import Transformer
from rasterio.warp import Resampling, reproject

from src.models.freeboard_index import freeboard
from src.risk.area_volume_scaling import volume_range_km3
from src.risk.risk_score import risk_series


def require_frozen_preregistration() -> None:
    f = ROOT / "docs" / "PREREGISTRATION.md"
    if not f.exists() or "Status: FROZEN" not in f.read_text(encoding="utf-8"):
        sys.exit("docs/PREREGISTRATION.md is not marked 'Status: FROZEN'. Confirm and commit it before scoring real lakes.")


def gap_series(lake: dict, dates: pd.Series, stack_subdir: str) -> pd.DataFrame:
    pred = ROOT / "data" / "predictions" / lake["id"]
    stacks = sorted((ROOT / "data" / "interim" / lake["id"] / stack_subdir).glob("*.tif"))
    with rasterio.open(stacks[0]) as s:
        transform, crs, shape = s.transform, s.crs, (s.height, s.width)
    dem = np.full(shape, np.nan, "float32")
    with rasterio.open(ROOT / "data" / "raw" / lake["id"] / "dem" / "dem.tif") as s:
        reproject(rasterio.band(s, 1), dem, dst_transform=transform, dst_crs=crs, dst_nodata=np.nan,
                  resampling=Resampling.bilinear)
    to_grid = Transformer.from_crs(4326, crs, always_xy=True)
    centre = to_grid.transform(lake["lon"], lake["lat"])
    crest = lake["crest_points"]
    xy = np.column_stack(to_grid.transform([p["lon"] for p in crest], [p["lat"] for p in crest]))
    elev = np.array([p["elev_m"] for p in crest], float)
    roi = np.load(pred / "roi.npy")
    rows = [freeboard(np.load(pred / f"{d:%Y-%m-%d}.npy") > 0.5, roi, dem, transform, centre, xy, elev,
                      lake["dam"]["has_outlet_channel"]) for d in dates]
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lake", required=True)
    ap.add_argument("--stack-subdir", default="stacked")
    ap.add_argument("--no-per-track", action="store_true", help="use the series without removing orbit-track offsets")
    ap.add_argument("--no-freeboard", action="store_true", help="area and volume only, to compare lakes without crest points")
    a = ap.parse_args()
    require_frozen_preregistration()

    lake = {l["id"]: l for l in yaml.safe_load(open(ROOT / "configs" / "lakes.yaml", encoding="utf-8"))["lakes"]}[a.lake]
    cfg = yaml.safe_load(open(ROOT / "configs" / "pipeline.yaml", encoding="utf-8"))
    d = pd.read_csv(ROOT / "data" / "predictions" / a.lake / "area_series.csv", parse_dates=["date"])
    d = d.sort_values("date").reset_index(drop=True)
    df = pd.DataFrame({"date": d["date"], "area_km2": d["lake_area_m2"] / 1e6})
    if not a.no_per_track:
        trk = {}
        for f in (ROOT / "data" / "raw" / a.lake / "s1").glob("*_meta.json"):
            m = json.loads(f.read_text())
            trk[m["date"]] = m["properties"].get("relativeOrbitNumber_start")
        df["track"] = df["date"].dt.strftime("%Y-%m-%d").map(trk)
        if df["track"].isna().any():
            sys.exit("some scenes have no Sentinel-1 track metadata; build stacks on Sentinel-1 dates or use --no-per-track")
    gaps = None
    if lake["crest_points"] and not a.no_freeboard:
        gaps = gap_series(lake, df["date"], a.stack_subdir)
        df["gap_m"] = gaps["horizontal_gap_m"]
    else:
        print("freeboard left out (no crest points, or --no-freeboard); the other weights are renormalised")

    out = risk_series(df, cfg["risk"], cfg["volume_scaling"], lake["dam"]["has_outlet_channel"])
    out["area_km2"] = df["area_km2"]
    low, high = volume_range_km3(df["area_km2"], cfg["volume_scaling"])
    out["volume_low_m3"], out["volume_high_m3"] = low * 1e9, high * 1e9
    if gaps is not None:
        out = pd.concat([out, gaps], axis=1)
    out["used_optical"] = d["used_optical"]
    dest = ROOT / "data" / "risk"
    dest.mkdir(parents=True, exist_ok=True)
    name = a.lake + "_risk" + ("_nofreeboard" if a.no_freeboard else "") + ("_plainseries" if a.no_per_track else "")
    out.to_csv(dest / f"{name}.csv", index=False)
    print(f"{len(out)} scenes, {int(out['alert'].sum())} alerts -> {dest / (name + '.csv')}")


if __name__ == "__main__":
    main()
