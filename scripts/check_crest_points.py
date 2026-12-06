"""Check a crest-point CSV against the DEM and the inventory outline. Read-only: nothing is written to lakes.yaml.

    python scripts/check_crest_points.py thame_lower_ngole_crest_points.csv --lake thame_lower_ngole --tp-id 4556 --epsg 32645
    python scripts/check_crest_points.py jinwuco_crest_points.csv --lake jinwuco --tp-id 4880 --epsg 32646 --tp-year 2018

For every point: position and elevation against the DEM, height above the DEM lake level, true distance to the outline,
and the highest ground along the line from the nearest shore point outwards (a crest point should sit near it).
The DEM lake level is the 25th percentile of the DEM inside the outline (the DEM predates most lakes' present surface).
"""
import argparse
import heapq
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from rasterio.warp import Resampling, calculate_default_transform, reproject
from scipy import ndimage as ndi
from scipy.ndimage import map_coordinates
from shapely.geometry import Point
from shapely.ops import nearest_points

R = Path(__file__).resolve().parents[1]
TP = R / "data" / "external" / "third_pole_inventory" / "Third Pole"

ap = argparse.ArgumentParser()
ap.add_argument("csv")
ap.add_argument("--lake", required=True)
ap.add_argument("--tp-id", type=int, required=True)
ap.add_argument("--epsg", type=int, required=True)
ap.add_argument("--tp-year", type=int, default=2022)
a = ap.parse_args()

c = pd.read_csv(a.csv)
with rasterio.open(R / "data" / "raw" / a.lake / "dem" / "dem.tif") as s:
    T, W, H = calculate_default_transform(s.crs, f"EPSG:{a.epsg}", s.width, s.height, *s.bounds, resolution=10)
    z = np.full((H, W), np.nan, "float32")
    reproject(rasterio.band(s, 1), z, dst_transform=T, dst_crs=f"EPSG:{a.epsg}", dst_nodata=np.nan, resampling=Resampling.bilinear)
zf = np.nan_to_num(z, nan=float(np.nanmin(z)))
t22 = gpd.read_file(TP / "Third_Pole_Glacial Lake_2022.shp").to_crs(a.epsg)
poly = t22[t22.ID_L == a.tp_id].geometry.iloc[0]
if a.tp_year != 2022:
    ty = gpd.read_file(TP / f"Third_Pole_Glacial Lake_{a.tp_year}.shp").to_crs(a.epsg)
    hit = ty[ty.geometry.contains(poly.representative_point())]
    poly = hit.loc[hit.geometry.area.idxmax()].geometry if len(hit) else poly
if poly.geom_type != "Polygon":
    poly = max(poly.geoms, key=lambda g: g.area)
lake = rasterize([poly], out_shape=z.shape, transform=T).astype(bool)
water = float(np.nanpercentile(z[lake], 25))
print(f"{a.lake}: outline {poly.area / 1e6:.3f} km2 ({a.tp_year}), DEM lake level {water:.1f} m, DEM inside outline p5/p50/p95 "
      f"{np.nanpercentile(z[lake], [5, 50, 95]).round(1)}, DEM shape {z.shape}")


def samp(x, y):
    col, row = ~T * (np.atleast_1d(x).astype(float), np.atleast_1d(y).astype(float))
    v = map_coordinates(zf, [row - 0.5, col - 0.5], order=1)
    return v if np.ndim(x) else v[0]


out = []
for _, p in c.iterrows():
    P = Point(p.utm_x, p.utm_y)
    n = nearest_points(poly.exterior, P)[0]
    g = P.distance(poly.exterior)
    u = np.array([P.x - n.x, P.y - n.y]) / max(g, 1e-9)
    s = np.arange(0, 601, 5.0)
    e = samp(n.x + u[0] * s, n.y + u[1] * s)
    run = np.maximum.accumulate(e)
    stop = np.argmax(run - e > 20) if (run - e > 20).any() else len(e)
    k = int(np.argmax(e[:stop]))
    out.append(dict(id=p.id,
                    csv_elev=p.elev_m, dem_elev=round(float(samp(p.utm_x, p.utm_y)), 1), above_water=round(p.elev_m - water, 1),
                    csv_shore_m=p.shore_to_point_m, true_gap_m=round(g), inside_outline=poly.contains(P),
                    crest_on_line_m=int(s[k]), crest_elev=round(float(e[k]), 1), higher_by=round(float(e[k] - p.elev_m), 1)))
print(pd.DataFrame(out).to_string(index=False))
sp = np.hypot(np.diff(c.utm_x), np.diff(c.utm_y))
print("spacing between consecutive points (m):", sp.round(0))

seen, queue, par = lake.copy(), [], {}
for r, cc in zip(*np.nonzero(ndi.binary_dilation(lake) & ~lake)):
    seen[r, cc] = True
    par[(r, cc)] = None
    heapq.heappush(queue, (zf[r, cc], r, cc))
lev, spill = -1e9, None
while queue:
    e, r, cc = heapq.heappop(queue)
    if e > lev:
        lev, spill = e, (r, cc)
    if e < water - 60:
        break
    for i in (r - 1, r, r + 1):
        for j in (cc - 1, cc, cc + 1):
            if 0 <= i < H and 0 <= j < W and not seen[i, j]:
                seen[i, j] = True
                par[(i, j)] = (r, cc)
                heapq.heappush(queue, (zf[i, j], i, j))
sx, sy = rasterio.transform.xy(T, *spill)
print(f"DEM spill level {lev:.1f} m = {lev - water:.1f} m above the DEM lake level, at ({sx:.0f}, {sy:.0f}); "
      f"nearest crest point {np.hypot(c.utm_x - sx, c.utm_y - sy).min():.0f} m away")
