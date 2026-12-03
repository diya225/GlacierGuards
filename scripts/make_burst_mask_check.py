"""Overlay predicted lake masks on the Sentinel-2 images around the South Lhonak burst (visual check only).

    python scripts/make_burst_mask_check.py
Output: reports/figures/south_lhonak_burst_mask_check.png
Red = current series, yellow = old single-tile series. Cyan dotted = 2022 manual inventory outline (pre-burst).
"""
import json
import sys
from pathlib import Path

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R))
import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio import features

from src.preprocessing.coregister_stack import reproject_to_grid

L = "south_lhonak"
PAIRS = ["2023-09-28", "2023-10-07", "2023-10-10", "2023-10-19", "2023-10-31", "2023-11-03"]  # Sentinel-1 dates
with rasterio.open(R / f"data/interim/{L}/stacked_s1date/{PAIRS[0]}.tif") as r:
    tr, crs, shape = r.transform, r.crs, (r.height, r.width)
roi = np.load(R / f"data/predictions/{L}/roi.npy")
tp = gpd.read_file(R / "data/external/third_pole_inventory/Third Pole/Third_Pole_Glacial Lake_2022.shp").to_crs(crs)
ref = features.rasterize(list(tp[tp.ID_L == 4272].geometry), out_shape=shape, transform=tr, default_value=1).astype(bool)
ys, xs = np.where(ref)
win = (slice(ys.min() - 50, ys.max() + 50), slice(xs.min() - 50, xs.max() + 50))
fig, axes = plt.subplots(3, 2, figsize=(14, 12))
for ax, d in zip(axes.ravel(), PAIRS):
    s2 = json.loads((R / f"data/interim/{L}/stacked_s1date/{d}_meta.json").read_text())["s2_date"]
    b = reproject_to_grid(R / f"data/raw/{L}/s2/{s2}.tif", tr, crs, shape)  # B2 B3 B4 B8 B11
    img = np.stack([b[4], b[3], b[1]], -1)  # SWIR, NIR, green: water dark blue, ice cyan, cloud white
    img = np.clip(img / np.array([5000, 7000, 7000]), 0, 1)
    ax.imshow(img[win])
    ax.contour(ref[win], [0.5], colors="cyan", linewidths=0.8, linestyles=":")
    areas = []
    for folder, colour in ((f"{L}_singletile", "yellow"), (L, "red")):
        m = (np.load(R / f"data/predictions/{folder}/{d}.npy") > 0.5) & roi
        ax.contour(m[win], [0.5], colors=colour, linewidths=1.1)
        areas.append(m.sum() * 1e-4)
    ax.set_title(f"radar {d}, optical {s2}:  old {areas[0]:.2f} km2 (yellow), new {areas[1]:.2f} km2 (red)", fontsize=10)
    ax.axis("off")
fig.suptitle("South Lhonak: predicted masks on Sentinel-2 (SWIR/NIR/green). Cyan dotted = 2022 manual outline. Contains modified Copernicus Sentinel data 2023.", fontsize=11)
fig.tight_layout()
fig.savefig(R / "reports/figures/south_lhonak_burst_mask_check.png", dpi=120)
