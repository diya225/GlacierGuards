"""Test 3: threshold-based area series (NDWI, VV) run through the same burst detector as the U-Net.

Rules: docs/OUTBURST_BASELINE.md.   python scripts/outburst_baseline.py
Output: reports/outburst_baseline/{method}/ and reports/outburst_baseline/summary.csv
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

R = Path(__file__).resolve().parents[1]
OUT = R / "reports" / "outburst_baseline"
BURSTS = {"south_lhonak": "2023-10-04", "thame_lower_ngole": "2024-08-16", "jinwuco": "2020-06-26",
          "chamai": "2021-10-05", "imja_tsho": None, "thulagi": None}
VV, NDWI_GREEN, NODATA = 0, 3, -9999.0
MIN_VALID, DETECT_DAYS = 0.8, 30
METHODS = {"ndwi_0.3": (NDWI_GREEN, lambda b: b > 0.3, True), "vv_-15dB": (VV, lambda b: b < -15.0, False)}


def series(lake, band, rule, optical):
    base = pd.read_csv(R / "data" / "predictions" / lake / "area_series.csv")
    roi = np.load(R / "data" / "predictions" / lake / "roi.npy")
    rows = []
    for d in base["date"]:
        with rasterio.open(R / "data" / "interim" / lake / "stacked_s1date" / f"{d}.tif") as s:
            b = s.read(band + 1)
            px = abs(s.transform.a * s.transform.e)
        valid = np.isfinite(b) & (b != NODATA)
        if valid[roi].mean() < MIN_VALID:
            continue
        rows.append({"date": d, "lake_area_m2": float((valid & roi & rule(b)).sum() * px), "used_optical": optical})
    return pd.DataFrame(rows)


def main():
    summary = []
    for method in ("unet", *METHODS):
        folder = OUT / method
        folder.mkdir(parents=True, exist_ok=True)
        for lake, burst in BURSTS.items():
            if method == "unet":
                inp = R / "data" / "predictions" / lake / "area_series.csv"
            else:
                inp = folder / f"{lake}_area_series.csv"
                series(lake, *METHODS[method]).to_csv(inp, index=False)
            for mode in ("plain", "per_track"):
                cmd = [sys.executable, str(R / "src" / "training" / "burst_detection.py"), "--lake", lake, "--burst-date",
                       burst or "2100-01-01", "--input", str(inp), "--out-dir", str(folder)]
                if mode == "per_track":
                    cmd.append("--per-track")
                run = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
                row = {"method": method, "mode": mode, "lake": lake, "burst": burst or "quiet"}
                if run.returncode:
                    row["result"] = "ERROR: " + run.stderr.strip().splitlines()[-1]
                    summary.append(row)
                    continue
                f = folder / ("per_track" if mode == "per_track" else "") / f"{lake}_burst_detection{'_pertrack' if mode == 'per_track' else ''}.csv"
                t = pd.read_csv(f, parse_dates=["date"])
                pairs = t[t.gap_days <= 15]
                pre = pairs[pairs.period == "pre"]
                row.update(scenes=len(t), pre_pairs=len(pre), false_alarms=int(pre.flag.sum()))
                if "NOT EVALUABLE" in run.stdout or not len(pre):
                    row["result"] = "not evaluable"
                elif burst:
                    b = pd.Timestamp(burst)
                    hit = t[t.flag & (t.date >= b) & (t.date <= b + pd.Timedelta(days=DETECT_DAYS))]
                    after = pairs[(pairs.date >= b) & (pairs.date <= b + pd.Timedelta(days=DETECT_DAYS))]
                    row["pairs_in_window"] = len(after)
                    row["result"] = f"detected {hit.date.iloc[0].date()}" if len(hit) else ("missed" if len(after) else "no comparable scenes")
                else:
                    row["result"] = "quiet"
                summary.append(row)
    s = pd.DataFrame(summary)
    s.to_csv(OUT / "summary.csv", index=False)
    print(s.to_string(index=False))


if __name__ == "__main__":
    main()
