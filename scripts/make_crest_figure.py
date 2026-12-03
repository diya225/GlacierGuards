"""South Lhonak frontal-moraine crest: DEM cross-sections checked against pre- and post-burst Sentinel-2.

Writes reports/figures/south_lhonak_frontal_crest.png and ..._points.csv. These are PROPOSED points for the
team to check in QGIS; nothing is written to configs/lakes.yaml.

    .venv\\Scripts\\python.exe scripts/make_crest_figure.py
"""
import csv
import heapq
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.colors import LightSource
from rasterio.features import rasterize
from rasterio.warp import Resampling, calculate_default_transform, reproject
from scipy import ndimage as ndi
from scipy.ndimage import map_coordinates
from shapely.geometry import Point

R = Path(__file__).resolve().parents[1]
OUT = R / "reports" / "figures"
CENTRE = np.array([618880.0, 3088400.0])  # origin of the fan, inside the east end of the lake (UTM 45N)
# (compass bearing, search window in metres beyond the shore). The windows keep the picks on the outer part of
# the flat top, because inner and outer highs there differ by less than 1 m.
SECTIONS = [(49, 150, 230), (57, 220, 300), (65, 260, 320), (73, 260, 340),
            (81, 270, 350), (89, 180, 290), (97, 170, 280), (105, 170, 280)]
EXT = (618350, 619850, 3087950, 3089050)

with rasterio.open(R / "data/raw/south_lhonak/dem/dem.tif") as s:
    T, W, H = calculate_default_transform(s.crs, "EPSG:32645", s.width, s.height, *s.bounds, resolution=10)
    z = np.full((H, W), np.nan, "float32")
    reproject(rasterio.band(s, 1), z, dst_transform=T, dst_crs="EPSG:32645", dst_nodata=np.nan,
              resampling=Resampling.bilinear)
inv = gpd.read_file(R / "data/external/third_pole_inventory/Third Pole/Third_Pole_Glacial Lake_2022.shp")
poly = inv[inv.ID_L == 4272].to_crs(32645).geometry.iloc[0]
lake = rasterize([poly], out_shape=z.shape, transform=T).astype(bool)
water = float(np.percentile(z[lake], 25))  # flat water surface in the DEM


def spill_path():
    """Priority flood outwards from the lake: the route water takes when the DEM lake overflows."""
    seen, queue, parent = lake.copy(), [], {}
    for r, c in zip(*np.nonzero(ndi.binary_dilation(lake) & ~lake)):
        seen[r, c] = True
        parent[(r, c)] = None
        heapq.heappush(queue, (z[r, c], r, c))
    level, spill = -1e9, None
    while queue:
        e, r, c = heapq.heappop(queue)
        if e > level:
            level, spill = e, (r, c)
        if e < water - 60:
            break
        for a in (r - 1, r, r + 1):
            for b in (c - 1, c, c + 1):
                if 0 <= a < H and 0 <= b < W and not seen[a, b] and np.isfinite(z[a, b]):
                    seen[a, b] = True
                    parent[(a, b)] = (r, c)
                    heapq.heappush(queue, (z[a, b], a, b))
    path, p = [], (r, c)
    while p:
        path.append(p)
        p = parent[p]
    return np.array([rasterio.transform.xy(T, *p) for p in path[::-1]]), rasterio.transform.xy(T, *spill), float(level)


zf = np.nan_to_num(z, nan=float(np.nanmin(z)))


def sample(x, y):
    col, row = ~T * (x, y)
    return map_coordinates(zf, [row - 0.5, col - 0.5], order=1)


def profile(bearing):
    d = np.arange(0, 750, 5.0)
    x = CENTRE[0] + np.sin(np.radians(bearing)) * d
    y = CENTRE[1] + np.cos(np.radians(bearing)) * d
    start = np.nonzero([poly.contains(Point(a, b)) for a, b in zip(x, y)])[0].max() + 1
    return d[start:] - d[start], x[start:], y[start:], sample(x[start:], y[start:])


def toe_index(el, crest):
    """Outer toe: first point past a slope steeper than 20 deg where the slope (40 m window) falls below 10 deg."""
    steep = False
    for i in range(crest, len(el) - 8):
        slope = np.degrees(np.arctan((el[i] - el[i + 8]) / 40.0))
        steep |= slope > 20
        if steep and slope < 10:
            return i
    return None


path, spill, spill_z = spill_path()
points, zones, profs = [], [], {}
for n, (b, lo, hi) in enumerate(SECTIONS, 1):
    d, x, y, el = profile(b)
    win = np.nonzero((d >= lo) & (d <= hi))[0]
    i = win[np.argmax(el[win])]
    near = np.nonzero((d <= 380) & (el >= el[i] - 3))[0]  # ground within 3 m of the pick: the crest zone
    zones.append((x[near], y[near]))
    ll = gpd.GeoSeries([Point(x[i], y[i])], crs=32645).to_crs(4326).iloc[0]
    points.append(dict(id=f"C{n}", bearing=b, utm_x=round(float(x[i])), utm_y=round(float(y[i])),
                       lat=round(ll.y, 5), lon=round(ll.x, 5), elev_m=round(float(el[i]), 1),
                       above_dem_water_m=round(float(el[i]) - water, 1), shore_to_point_m=int(d[i]),
                       zone_inner_m=int(d[near].min()), zone_outer_m=int(d[near].max())))
    profs[b] = (d, el, i)

dims = []
for b in (65, 73, 81, 89, 97):
    d, el, i = profs[b]
    t = toe_index(el, i)
    if t is not None:
        dims.append((b, el[i] - el[t], d[t], el[t]))

OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "south_lhonak_frontal_crest_points.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=points[0].keys())
    w.writeheader()
    w.writerows(points)

HALO = [pe.withStroke(linewidth=3, foreground="black")]


def s2(date):
    with rasterio.open(R / f"data/raw/south_lhonak/s2/{date}.tif") as s:
        win = rasterio.windows.from_bounds(EXT[0], EXT[2], EXT[1], EXT[3], s.transform)
        a = s.read([3, 2, 1], window=win).astype(float)
    return np.clip(np.moveaxis(a, 0, 2) / 4200, 0, 1)


def label(ax, text, xy, xytext, colour="white"):
    ax.annotate(text, xy=xy, xytext=xytext, color=colour, fontsize=9, ha="center", weight="bold",
                path_effects=HALO, arrowprops=dict(arrowstyle="->", color=colour, lw=1.4))


def overlay(ax, labels=True):
    for zx, zy in zones:
        ax.plot(zx, zy, color="yellow", alpha=0.3, lw=9, solid_capstyle="round")
    px, py = [p["utm_x"] for p in points], [p["utm_y"] for p in points]
    ax.plot(px, py, "-", color="yellow", lw=2, path_effects=HALO)
    ax.plot(px, py, "o", color="yellow", mec="black", ms=6)
    if labels:
        for p in points:
            ax.text(p["utm_x"] + 18, p["utm_y"] - 8, p["id"], color="yellow", fontsize=8, weight="bold",
                    path_effects=HALO)
    ax.plot(path[:, 0], path[:, 1], "--", color="#33ddff", lw=1.8)
    ax.plot(*spill, "*", color="red", ms=14, mec="white")
    ax.set_xlim(EXT[0], EXT[1])
    ax.set_ylim(EXT[2], EXT[3])
    ax.set_xticks([])
    ax.set_yticks([])
    ax.plot([619550, 619850 - 50], [3088000, 3088000], color="white", lw=3, path_effects=HALO)
    ax.text(619675, 3088025, "250 m", color="white", ha="center", fontsize=9, path_effects=HALO)


fig, ax = plt.subplots(2, 2, figsize=(16, 12.6), dpi=140)
extent = [EXT[0], EXT[1], EXT[2], EXT[3]]

a = ax[0, 0]
a.imshow(s2("2022-10-29"), extent=extent, interpolation="bilinear")
overlay(a)
a.set_title("A. Sentinel-2, 29 Oct 2022 (before the burst)")
label(a, "South Lhonak Lake", (618650, 3088300), (618570, 3088170))
label(a, "Outlet: lowest rim of the lake", spill, (618720, 3088850), "#ff6b6b")
label(a, "Outlet stream (DEM flow route)", (619320, 3088668), (619590, 3088880), "#33ddff")
label(a, "Frontal moraine crest\n(proposed)", (619290, 3088500), (619620, 3088400), "yellow")

a = ax[0, 1]
extent_dem = [T.c, T.c + 10 * W, T.f - 10 * H, T.f]
a.imshow(LightSource(315, 45).hillshade(zf, vert_exag=1.5, dx=10, dy=10), cmap="gray", extent=extent_dem)
cs = a.contour(np.flipud(zf), levels=np.arange(5120, 5361, 10), extent=extent_dem, colors="#c07a20",
               linewidths=0.55, origin="lower")
a.clabel(cs, levels=[5140, 5180, 5220, 5260, 5300], fontsize=7, fmt="%d")
a.plot(*poly.exterior.xy, color="cyan", lw=1)
overlay(a)
a.set_title("B. GLO-30 DEM hillshade, 10 m contours, 2022 inventory outline (cyan)")

a = ax[1, 0]
a.imshow(s2("2023-10-29"), extent=extent, interpolation="bilinear")
overlay(a, labels=False)
a.set_title("C. Sentinel-2, 29 Oct 2023 (after the burst), same overlay")
label(a, "Trench cut along the outlet route", (619110, 3088690), (618750, 3088880), "#ff6b6b")

a = ax[1, 1]
for b, colour in ((65, "#1f77b4"), (81, "#d62728"), (97, "#2ca02c")):
    d, el, i = profs[b]
    pid = next(p["id"] for p in points if p["bearing"] == b)
    a.plot(d, el, color=colour, label=f"through {pid} (bearing {b} deg)")
    a.plot(d[i], el[i], "o", color=colour, mec="black")
    t = toe_index(el, i)
    if t is not None:
        a.plot(d[t], el[t], "v", color=colour, mec="black")
a.axhline(water, ls=":", color="teal")
a.text(5, water - 4, f"DEM lake surface {water:.1f} m", color="teal", fontsize=9)
a.set_xlim(0, 580)
a.set_xlabel("distance from lake shore, outwards (m)")
a.set_ylabel("DEM elevation (m)")
a.set_title("D. Cross-sections: circle = crest point, triangle = outer toe")
a.grid(alpha=0.3)
a.legend(fontsize=9)

fig.suptitle("South Lhonak Lake: proposed frontal-moraine crest points (C1 to C8). For team checking; not field-verified.",
             fontsize=14, weight="bold")
fig.text(0.5, 0.008, "Yellow band = ground within 3 m of each point's height along its cross-section (how uncertain the "
         "position is on the flat top). DEM: Copernicus GLO-30 on a 10 m grid; real detail about 30 m.\n"
         "Contains modified Copernicus Sentinel data 2022-2023 and Copernicus DEM. Lake outline: Third Pole inventory 2022.",
         ha="center", fontsize=9)
fig.tight_layout(rect=(0, 0.035, 1, 0.96))
fig.savefig(OUT / "south_lhonak_frontal_crest.png")

print(f"DEM water {water:.1f} m; spill {spill_z:.1f} m ({spill_z - water:.1f} m above water) at {spill}")
for p in points:
    print(p)
for b, height, width, toe in dims:
    print(f"bearing {b}: height {height:.0f} m, shore-to-toe width {width:.0f} m, toe {toe:.0f} m")
