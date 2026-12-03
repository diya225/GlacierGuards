"""
generate_moraine_csv.py — Automate moraine crest-point measurements and CSV export.

Reads manually digitized crest points from a lake's moraine GeoPackage
(without modifying the GeoPackage), computes UTM/WGS84 coordinates, compass
bearings from a fixed origin, 10 m Copernicus DEM elevations, 25th-percentile
lake water elevation from the 2022 Third Pole lake polygon, shoreline-to-crest
ray distances, and contiguous ±3 m crest-zone bounds along each ray.

Usage
-----
    python -m src.labeling.generate_moraine_csv --lake south_lhonak

Outputs
-------
    data/labels/manual/{lake_id}/{lake_id}_crest_points.csv
    data/labels/manual/{lake_id}/{lake_id}_crest_measurements_report.json
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import rasterio
from pyproj import CRS, Transformer
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.transform import Affine
from shapely.geometry import LineString, Point
from shapely.ops import unary_union

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing.coregister_stack import (
    NODATA_VALUE,
    build_reference_grid,
    reproject_to_grid,
)
from src.utils.config_loader import get_lake_by_id

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

CSV_COLUMNS = [
    "id",
    "bearing",
    "utm_x",
    "utm_y",
    "lat",
    "lon",
    "elev_m",
    "above_dem_water_m",
    "shore_to_point_m",
    "zone_inner_m",
    "zone_outer_m",
]

# Fixed bearing origins per lake (UTM X, UTM Y, CRS)
DEFAULT_LAKE_ORIGINS: dict[str, tuple[float, float, str]] = {
    "south_lhonak": (618880.0, 3088400.0, "EPSG:32645"),
}

DEFAULT_THIRD_POLE_CANDIDATES = [
    PROJECT_ROOT / "data" / "Third Pole" / "Third_Pole_Glacial Lake_2022.shp",
    PROJECT_ROOT
    / "data"
    / "external"
    / "third_pole_inventory"
    / "Third Pole"
    / "Third_Pole_Glacial Lake_2022.shp",
]


# ─────────────────────────────────────────────────────────────────────────────
# Coordinate & bearing helpers
# ─────────────────────────────────────────────────────────────────────────────


def _utm_crs_for_point(lat: float, lon: float) -> CRS:
    """Return the UTM CRS for a WGS84 lat/lon coordinate."""
    zone = int((lon + 180.0) / 6.0) + 1
    epsg = (32600 if lat >= 0 else 32700) + zone
    return CRS.from_epsg(epsg)


def compute_compass_bearing(
    origin_x: float,
    origin_y: float,
    target_x: float,
    target_y: float,
) -> float:
    """
    Calculate compass bearing in degrees clockwise from north [0, 360)
    from (origin_x, origin_y) to (target_x, target_y) in a projected CRS.
    """
    dx = target_x - origin_x
    dy = target_y - origin_y
    if dx == 0.0 and dy == 0.0:
        raise ValueError("Cannot compute bearing: target point coincides with origin.")
    return (math.degrees(math.atan2(dx, dy)) + 360.0) % 360.0


def resolve_point_coordinates(
    pts_gdf: gpd.GeoDataFrame,
    target_utm_crs: CRS | str,
    lake_lon: float | None = None,
    lake_lat: float | None = None,
) -> tuple[list[tuple[float, float, float, float]], list[str]]:
    """
    Return [(utm_x, utm_y, lat, lon), ...] for each point in `pts_gdf`.

    Handles EPSG:4326 layers, projected UTM layers, and the QGIS mismatch case
    where WGS84 lon/lat coordinates were written into a table whose GeoPackage
    CRS metadata claims a projected CRS.
    """
    target_crs = CRS.from_user_input(target_utm_crs)
    wgs84 = CRS.from_epsg(4326)
    warnings: list[str] = []

    if pts_gdf.empty:
        return [], warnings

    xs = [float(g.x) for g in pts_gdf.geometry if g is not None and not g.is_empty]
    ys = [float(g.y) for g in pts_gdf.geometry if g is not None and not g.is_empty]
    if not xs:
        raise ValueError("No non-empty point geometries found in crest_points layer.")

    looks_like_lonlat = (
        all(-180.0 <= x <= 180.0 for x in xs) and all(-90.0 <= y <= 90.0 for y in ys)
    )
    if looks_like_lonlat and lake_lon is not None and lake_lat is not None:
        looks_like_lonlat = all(
            abs(x - lake_lon) < 5.0 and abs(y - lake_lat) < 5.0
            for x, y in zip(xs, ys)
        )

    src_crs = CRS.from_user_input(pts_gdf.crs) if pts_gdf.crs is not None else None
    if src_crs is None:
        if looks_like_lonlat:
            src_crs = wgs84
            warnings.append("crest_points layer had no CRS; interpreted as EPSG:4326.")
        else:
            src_crs = target_crs
            warnings.append(
                f"crest_points layer had no CRS; interpreted as {target_crs.to_string()}."
            )
    elif src_crs.is_projected and looks_like_lonlat:
        warnings.append(
            f"CRS mismatch detected: layer metadata declares {src_crs.to_string()}, "
            "but stored point geometries are in geographic lon/lat degrees. "
            "Interpreting geometries as EPSG:4326 before transforming to "
            f"{target_crs.to_string()} (GeoPackage left unmodified)."
        )
        src_crs = wgs84

    to_utm = (
        Transformer.from_crs(src_crs, target_crs, always_xy=True)
        if src_crs != target_crs
        else None
    )
    to_wgs84 = (
        Transformer.from_crs(src_crs, wgs84, always_xy=True)
        if src_crs != wgs84
        else None
    )

    coords: list[tuple[float, float, float, float]] = []
    for idx, geom in enumerate(pts_gdf.geometry):
        if geom is None or geom.is_empty:
            raise ValueError(f"Row {idx} has null or empty geometry.")
        if geom.geom_type != "Point":
            raise ValueError(
                f"Row {idx} has geometry type '{geom.geom_type}' (expected 'Point')."
            )
        gx, gy = float(geom.x), float(geom.y)
        ux, uy = to_utm.transform(gx, gy) if to_utm is not None else (gx, gy)
        lon, lat = to_wgs84.transform(gx, gy) if to_wgs84 is not None else (gx, gy)
        coords.append((float(ux), float(uy), float(lat), float(lon)))

    return coords, warnings


# ─────────────────────────────────────────────────────────────────────────────
# DEM loading & sampling
# ─────────────────────────────────────────────────────────────────────────────


def load_or_build_10m_dem(
    dem_path: Path,
    lake: dict[str, Any],
    stacked_path: Path | None = None,
    target_resolution_m: int = 10,
) -> tuple[np.ndarray, Affine, CRS, float, dict[str, Any]]:
    """
    Load the canonical 10 m UTM DEM array, transform, CRS, nodata value, and metadata.

    Priority:
      1. Canonical stacked tensor (`stacked_path`, band 8 = elevation) if provided & exists.
      2. `dem_path` directly if it is already projected at `target_resolution_m`.
      3. Resample `dem_path` onto the canonical 10 m UTM grid using
         `coregister_stack.build_reference_grid()` and `reproject_to_grid()`.
    """
    if stacked_path is not None and Path(stacked_path).exists():
        stacked_path = Path(stacked_path)
        with rasterio.open(stacked_path) as src:
            # Canonical channel 7 (0-indexed) = band 8 (1-indexed) is 'elevation'
            band_idx = 8 if src.count >= 8 else 1
            arr = src.read(band_idx).astype(np.float32)
            nodata = float(src.nodata) if src.nodata is not None else NODATA_VALUE
            meta = {
                "dem_source": str(stacked_path),
                "dem_mode": "canonical_stacked_elevation_band",
                "band": band_idx,
                "crs": str(src.crs),
                "resolution_m": [abs(float(src.res[0])), abs(float(src.res[1]))],
                "shape": [int(src.height), int(src.width)],
                "nodata": nodata,
            }
            return arr, src.transform, CRS.from_user_input(src.crs), nodata, meta

    dem_path = Path(dem_path)
    if not dem_path.exists():
        raise FileNotFoundError(f"DEM file not found: {dem_path}")

    with rasterio.open(dem_path) as src:
        src_crs = CRS.from_user_input(src.crs) if src.crs is not None else None
        if src_crs is None:
            raise ValueError(f"DEM raster has no CRS defined: {dem_path}")

        res_x, res_y = abs(float(src.res[0])), abs(float(src.res[1]))
        if (
            src_crs.is_projected
            and math.isclose(res_x, float(target_resolution_m), abs_tol=0.1)
            and math.isclose(res_y, float(target_resolution_m), abs_tol=0.1)
        ):
            arr = src.read(1).astype(np.float32)
            nodata = float(src.nodata) if src.nodata is not None else NODATA_VALUE
            meta = {
                "dem_source": str(dem_path),
                "dem_mode": "native_projected_10m",
                "band": 1,
                "crs": str(src_crs),
                "resolution_m": [res_x, res_y],
                "shape": [int(src.height), int(src.width)],
                "nodata": nodata,
            }
            return arr, src.transform, src_crs, nodata, meta

    # Resample to the canonical 10 m UTM grid via coregister_stack.py utilities
    dst_crs, dst_transform, dst_h, dst_w = build_reference_grid(
        dem_path, lake, target_resolution_m=target_resolution_m
    )
    arr = reproject_to_grid(
        dem_path,
        dst_transform,
        dst_crs,
        (dst_h, dst_w),
        band_indices=[1],
        resampling=Resampling.bilinear,
    )[0]

    meta = {
        "dem_source": str(dem_path),
        "dem_mode": "resampled_10m_via_coregister_stack",
        "resampling": "bilinear",
        "band": 1,
        "crs": str(dst_crs),
        "resolution_m": [float(target_resolution_m), float(target_resolution_m)],
        "shape": [int(dst_h), int(dst_w)],
        "nodata": float(NODATA_VALUE),
    }
    return arr, dst_transform, CRS.from_user_input(dst_crs), float(NODATA_VALUE), meta


def sample_dem_array_at_xy(
    dem_arr: np.ndarray,
    transform: Affine,
    x: float,
    y: float,
    nodata: float | None = NODATA_VALUE,
) -> float | None:
    """
    Sample a 2-D DEM array at projected coordinate (x, y).
    Returns elevation in metres, or None if outside bounds or NoData/NaN.
    """
    col_f, row_f = ~transform * (x, y)
    col = int(math.floor(col_f))
    row = int(math.floor(row_f))
    h, w = dem_arr.shape
    if row < 0 or row >= h or col < 0 or col >= w:
        return None
    val = float(dem_arr[row, col])
    if not math.isfinite(val):
        return None
    if nodata is not None and math.isclose(val, float(nodata), rel_tol=0.0, abs_tol=1e-4):
        return None
    if math.isclose(val, float(NODATA_VALUE), rel_tol=0.0, abs_tol=1e-4):
        return None
    return val


# ─────────────────────────────────────────────────────────────────────────────
# Lake polygon, water-level elevation, shoreline ray, and ±3 m crest zone
# ─────────────────────────────────────────────────────────────────────────────


def discover_lake_polygon_path(explicit_path: Path | None = None) -> Path | None:
    """Locate the 2022 Third Pole glacial lake shapefile."""
    if explicit_path is not None:
        p = Path(explicit_path)
        return p if p.exists() else None
    for candidate in DEFAULT_THIRD_POLE_CANDIDATES:
        if candidate.exists():
            return candidate
    return None


def select_lake_polygon(
    polygon_path: Path,
    lake: dict[str, Any],
    target_crs: CRS | str,
    lake_id_field: str | None = None,
    lake_id_value: Any = None,
) -> tuple[Any, dict[str, Any]]:
    """
    Load the 2022 lake polygon matching `lake` and transform it to `target_crs`.
    """
    polygon_path = Path(polygon_path)
    if not polygon_path.exists():
        raise FileNotFoundError(f"Lake polygon shapefile not found: {polygon_path}")

    gdf = gpd.read_file(polygon_path)
    if gdf.empty:
        raise ValueError(f"Lake polygon dataset is empty: {polygon_path}")
    if gdf.crs is None:
        raise ValueError(f"Lake polygon dataset has no CRS defined: {polygon_path}")

    target_crs_obj = CRS.from_user_input(target_crs)

    if lake_id_field is not None and lake_id_value is not None:
        if lake_id_field not in gdf.columns:
            raise ValueError(
                f"Field '{lake_id_field}' not found in {polygon_path}. "
                f"Available fields: {list(gdf.columns)}"
            )
        matches = gdf[gdf[lake_id_field].astype(str) == str(lake_id_value)]
    else:
        # Match polygon containing the lake's verified WGS84 coordinate
        lake_pt_wgs84 = Point(float(lake["lon"]), float(lake["lat"]))
        to_poly = Transformer.from_crs("EPSG:4326", gdf.crs, always_xy=True)
        px, py = to_poly.transform(lake_pt_wgs84.x, lake_pt_wgs84.y)
        lake_pt = Point(px, py)
        matches = gdf[gdf.geometry.contains(lake_pt)]

    if matches.empty:
        raise ValueError(
            f"No polygon in {polygon_path} contains lake '{lake['id']}' "
            f"at ({lake['lat']}, {lake['lon']})."
        )
    if len(matches) > 1:
        # Take the largest containing polygon if overlapping entries exist
        matches_utm = matches.to_crs(target_crs_obj)
        best_idx = matches_utm.geometry.area.idxmax()
        matches = matches.loc[[best_idx]]

    row = matches.iloc[0]
    poly_utm = matches.to_crs(target_crs_obj).geometry.iloc[0]
    if poly_utm is None or poly_utm.is_empty:
        raise ValueError(f"Matched lake polygon is empty for '{lake['id']}'.")

    attrs = {
        k: (None if (isinstance(v, float) and math.isnan(v)) else v)
        for k, v in row.drop("geometry").to_dict().items()
    }
    meta = {
        "polygon_path": str(polygon_path),
        "source_crs": str(gdf.crs),
        "target_crs": str(target_crs_obj),
        "year": 2022 if "2022" in polygon_path.name else None,
        "polygon_id": attrs.get("ID_L"),
        "area_km2_utm": round(float(poly_utm.area) / 1e6, 4),
        "attributes": {
            k: (v.item() if isinstance(v, np.generic) else v)
            for k, v in attrs.items()
            if k in ("ID_L", "Region", "Dam_T", "Elev", "Area_2022", "Area_2020", "Area_2018")
        },
    }
    return poly_utm, meta


def derive_water_level_p25(
    dem_arr: np.ndarray,
    transform: Affine,
    lake_poly_utm: Any,
    nodata: float | None = NODATA_VALUE,
) -> tuple[float, int]:
    """
    Compute the 25th percentile of valid DEM elevations whose pixel centres fall
    inside `lake_poly_utm`. Returns (water_level_m, valid_pixel_count).
    """
    mask = rasterize(
        [(lake_poly_utm, 1)],
        out_shape=dem_arr.shape,
        transform=transform,
        fill=0,
        dtype=np.uint8,
        all_touched=False,  # pixel centres strictly inside polygon
    )
    inside_vals = dem_arr[mask == 1]
    valid_mask = np.isfinite(inside_vals)
    if nodata is not None:
        valid_mask &= ~np.isclose(inside_vals, float(nodata), rtol=0.0, atol=1e-4)
    valid_mask &= ~np.isclose(inside_vals, float(NODATA_VALUE), rtol=0.0, atol=1e-4)

    valid_vals = inside_vals[valid_mask]
    if valid_vals.size == 0:
        raise ValueError(
            "No valid DEM pixels found inside the lake polygon; "
            "cannot derive 25th-percentile water level."
        )
    water_level = float(np.percentile(valid_vals, 25))
    return water_level, int(valid_vals.size)


def _extract_intersection_points(geom: Any) -> list[Point]:
    """Recursively extract Point coordinates from any Shapely intersection geometry."""
    if geom is None or geom.is_empty:
        return []
    gtype = geom.geom_type
    if gtype == "Point":
        return [geom]
    if gtype == "MultiPoint":
        return list(geom.geoms)
    if gtype == "LineString":
        coords = list(geom.coords)
        return [Point(coords[0]), Point(coords[-1])]
    if gtype in ("MultiLineString", "GeometryCollection"):
        pts: list[Point] = []
        for sub in geom.geoms:
            pts.extend(_extract_intersection_points(sub))
        return pts
    return []


def compute_shoreline_intersection(
    origin_x: float,
    origin_y: float,
    point_x: float,
    point_y: float,
    bearing_deg: float,
    lake_poly_utm: Any,
    ray_extension_m: float = 2000.0,
) -> tuple[tuple[float, float] | None, float | None, list[str]]:
    """
    Intersect the ray from (origin_x, origin_y) at `bearing_deg` with the boundary
    of `lake_poly_utm` on the segment between the origin and the crest point.

    Returns ((shore_x, shore_y), shore_to_point_m, warnings).
    """
    warnings: list[str] = []
    rad = math.radians(bearing_deg)
    vx = math.sin(rad)
    vy = math.cos(rad)
    d_pt = math.hypot(point_x - origin_x, point_y - origin_y)

    total_len = d_pt + ray_extension_m
    ray = LineString(
        [(origin_x, origin_y), (origin_x + vx * total_len, origin_y + vy * total_len)]
    )

    boundary = lake_poly_utm.boundary
    inter = ray.intersection(boundary)
    raw_pts = _extract_intersection_points(inter)

    # Project onto ray parameter t in [0, d_pt]
    eps = 1e-6
    candidates: list[tuple[float, float, float]] = []
    for p in raw_pts:
        t = (p.x - origin_x) * vx + (p.y - origin_y) * vy
        if -eps <= t <= d_pt + eps:
            candidates.append((max(0.0, min(d_pt, t)), float(p.x), float(p.y)))

    # Deduplicate near-identical intersections (within 0.1 m)
    candidates.sort(key=lambda c: c[0])
    unique_cands: list[tuple[float, float, float]] = []
    for c in candidates:
        if not unique_cands or abs(c[0] - unique_cands[-1][0]) > 0.1:
            unique_cands.append(c)

    if not unique_cands:
        warnings.append(
            "Ray from origin to crest point did not intersect the 2022 lake shoreline "
            "between origin and crest point."
        )
        return None, None, warnings

    if len(unique_cands) > 1:
        warnings.append(
            f"Ray intersected lake boundary {len(unique_cands)} times between origin "
            f"and crest point (distances {[round(c[0], 1) for c in unique_cands]} m); "
            "using outermost shoreline crossing closest to crest point."
        )

    t_shore, sx, sy = unique_cands[-1]
    shore_to_point_m = d_pt - t_shore
    return (sx, sy), shore_to_point_m, warnings


def compute_crest_zone(
    shore_x: float,
    shore_y: float,
    bearing_deg: float,
    shore_to_point_m: float,
    crest_elev_m: float,
    dem_arr: np.ndarray,
    transform: Affine,
    nodata: float | None = NODATA_VALUE,
    tolerance_m: float = 3.0,
    step_m: float = 10.0,
    max_ray_beyond_point_m: float = 2000.0,
) -> tuple[float | None, float | None, list[str]]:
    """
    Sample the 10 m DEM at `step_m` intervals along the bearing ray starting from
    the shoreline intersection, find the contiguous qualifying interval
    (|dem - crest_elev_m| <= tolerance_m) containing the crest point, and return
    (zone_inner_m, zone_outer_m, warnings).
    """
    warnings: list[str] = []
    rad = math.radians(bearing_deg)
    vx = math.sin(rad)
    vy = math.cos(rad)

    max_dist = shore_to_point_m + max_ray_beyond_point_m
    n_max = int(math.floor(max_dist / step_m)) + 1

    # Sample along ray until exiting DEM bounds (no extrapolation)
    distances: list[float] = []
    values: list[float | None] = []
    in_dem_started = False
    for i in range(n_max):
        s = i * step_m
        x = shore_x + vx * s
        y = shore_y + vy * s
        col_f, row_f = ~transform * (x, y)
        col, row = int(math.floor(col_f)), int(math.floor(row_f))
        h, w = dem_arr.shape
        if row < 0 or row >= h or col < 0 or col >= w:
            if in_dem_started:
                # Reached end of DEM coverage — stop without extrapolating
                break
            distances.append(s)
            values.append(None)
            continue
        in_dem_started = True
        val = sample_dem_array_at_xy(dem_arr, transform, x, y, nodata=nodata)
        distances.append(s)
        values.append(val)

    if not distances:
        warnings.append("Ray did not overlap DEM coverage; cannot determine crest zone.")
        return None, None, warnings

    qualifying = [
        (v is not None and abs(v - crest_elev_m) <= tolerance_m) for v in values
    ]

    # Index of the sample closest to the crest point along the ray
    idx_pt = int(round(shore_to_point_m / step_m))
    if idx_pt < 0 or idx_pt >= len(distances):
        warnings.append(
            f"Crest point distance ({shore_to_point_m:.1f} m) falls outside sampled DEM "
            f"ray coverage (max {distances[-1]:.1f} m)."
        )
        return None, None, warnings

    if not qualifying[idx_pt]:
        val_at_idx = values[idx_pt]
        warnings.append(
            f"Picked crest point sample at s={distances[idx_pt]:.1f} m does not qualify "
            f"(sampled={val_at_idx}, crest_elev_m={crest_elev_m:.2f}, tol=±{tolerance_m} m)."
        )
        return None, None, warnings

    # Expand contiguously backward and forward from idx_pt
    i_start = idx_pt
    while i_start > 0 and qualifying[i_start - 1]:
        i_start -= 1

    i_end = idx_pt
    while i_end < len(distances) - 1 and qualifying[i_end + 1]:
        i_end += 1

    if i_end == len(distances) - 1:
        warnings.append(
            f"Qualifying ±{tolerance_m} m crest zone reached the end of the sampled ray "
            f"at {distances[i_end]:.1f} m; zone_outer_m may be truncated by DEM/ray extent."
        )

    # Flag if a NoData gap immediately borders the detected interval
    if i_start > 0 and values[i_start - 1] is None:
        warnings.append(
            f"NoData gap encountered immediately inside zone_inner_m at {distances[i_start - 1]:.1f} m."
        )
    if i_end < len(distances) - 1 and values[i_end + 1] is None:
        warnings.append(
            f"NoData gap encountered immediately outside zone_outer_m at {distances[i_end + 1]:.1f} m."
        )

    return float(distances[i_start]), float(distances[i_end]), warnings


# ─────────────────────────────────────────────────────────────────────────────
# Main pipeline
# ─────────────────────────────────────────────────────────────────────────────


def _fmt(val: float | None, decimals: int) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return ""
    return f"{val:.{decimals}f}"


def generate_moraine_csv(
    lake_id: str,
    gpkg_path: Path | None = None,
    layer_name: str = "crest_points",
    dem_path: Path | None = None,
    stacked_path: Path | None = None,
    lake_polygon_path: Path | None = None,
    origin_x: float | None = None,
    origin_y: float | None = None,
    origin_crs: str | None = None,
    select_rows: list[int] | None = None,
    exclude_rows: list[int] | None = None,
    output_dir: Path | None = None,
    zone_tolerance_m: float = 3.0,
    step_m: float = 10.0,
    ray_extension_m: float = 2000.0,
    allow_missing_polygon: bool = False,
) -> tuple[Path, Path, dict[str, Any]]:
    """
    Generate `{lake_id}_crest_points.csv` and `{lake_id}_crest_measurements_report.json`.
    """
    if select_rows is not None and exclude_rows is not None:
        raise ValueError("Specify at most one of select_rows or exclude_rows, not both.")

    lake = get_lake_by_id(lake_id)
    gpkg_path = Path(gpkg_path) if gpkg_path else (
        PROJECT_ROOT / "data" / "labels" / "manual" / lake_id / f"{lake_id}_moraine.gpkg"
    )
    if not gpkg_path.exists():
        raise FileNotFoundError(f"Moraine GeoPackage not found: {gpkg_path}")

    out_dir = Path(output_dir) if output_dir else (
        PROJECT_ROOT / "data" / "labels" / "manual" / lake_id
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    # Resolve target UTM CRS and bearing origin
    if origin_x is not None and origin_y is not None:
        ox, oy = float(origin_x), float(origin_y)
        utm_crs = CRS.from_user_input(
            origin_crs or _utm_crs_for_point(lake["lat"], lake["lon"])
        )
    elif lake_id in DEFAULT_LAKE_ORIGINS:
        ox, oy, default_crs_str = DEFAULT_LAKE_ORIGINS[lake_id]
        utm_crs = CRS.from_user_input(origin_crs or default_crs_str)
    else:
        utm_crs = CRS.from_user_input(
            origin_crs or _utm_crs_for_point(lake["lat"], lake["lon"])
        )
        t_orig = Transformer.from_crs("EPSG:4326", utm_crs, always_xy=True)
        ox, oy = t_orig.transform(float(lake["lon"]), float(lake["lat"]))

    # Load crest points (read-only; never modify GeoPackage)
    pts_gdf = gpd.read_file(gpkg_path, layer=layer_name)
    total_features = len(pts_gdf)
    if total_features == 0:
        raise ValueError(f"Layer '{layer_name}' in {gpkg_path} contains 0 features.")

    # Explicit row selection (never silently drop points)
    all_indices = list(range(total_features))
    if select_rows is not None:
        invalid_idx = [i for i in select_rows if i < 0 or i >= total_features]
        if invalid_idx:
            raise ValueError(
                f"select_rows contains out-of-range indices {invalid_idx} "
                f"(valid: 0..{total_features - 1})."
            )
        selected_indices = sorted(set(select_rows))
    elif exclude_rows is not None:
        invalid_idx = [i for i in exclude_rows if i < 0 or i >= total_features]
        if invalid_idx:
            raise ValueError(
                f"exclude_rows contains out-of-range indices {invalid_idx} "
                f"(valid: 0..{total_features - 1})."
            )
        excl = set(exclude_rows)
        selected_indices = [i for i in all_indices if i not in excl]
    else:
        selected_indices = all_indices

    if not selected_indices:
        raise ValueError("No crest points remain after applying row selection.")

    pts_sel = pts_gdf.iloc[selected_indices].copy().reset_index(drop=True)
    coords, coord_warnings = resolve_point_coordinates(
        pts_sel,
        target_utm_crs=utm_crs,
        lake_lon=float(lake["lon"]),
        lake_lat=float(lake["lat"]),
    )

    warnings: list[str] = list(coord_warnings)
    errors: list[str] = []

    # Load or build canonical 10 m UTM DEM
    if dem_path is None:
        dem_path = PROJECT_ROOT / "data" / "raw" / lake_id / "dem" / "dem.tif"
    if stacked_path is None:
        stacked_dir = PROJECT_ROOT / "data" / "interim" / lake_id / "stacked"
        stacked_files = sorted(stacked_dir.glob("*.tif")) if stacked_dir.exists() else []
        stacked_path = stacked_files[-1] if stacked_files else None

    dem_arr, dem_transform, dem_crs, dem_nodata, dem_meta = load_or_build_10m_dem(
        dem_path=Path(dem_path),
        lake=lake,
        stacked_path=stacked_path,
        target_resolution_m=int(round(step_m)),
    )
    if dem_crs != utm_crs:
        raise ValueError(
            f"DEM CRS ({dem_crs}) does not match bearing origin CRS ({utm_crs})."
        )

    # Locate & load 2022 Third Pole lake polygon (explicit runtime dependency)
    resolved_poly_path = discover_lake_polygon_path(lake_polygon_path)
    lake_poly_utm = None
    poly_meta: dict[str, Any] | None = None
    water_level_m: float | None = None
    water_level_pixels: int | None = None

    if resolved_poly_path is None:
        msg = (
            "Required 2022 Third Pole lake polygon shapefile not found "
            f"(checked: {[str(p) for p in DEFAULT_THIRD_POLE_CANDIDATES]}). "
            "Cannot compute above_dem_water_m, shore_to_point_m, zone_inner_m, or zone_outer_m."
        )
        if not allow_missing_polygon:
            raise FileNotFoundError(msg)
        warnings.append(msg)
    else:
        lake_poly_utm, poly_meta = select_lake_polygon(
            resolved_poly_path, lake=lake, target_crs=utm_crs
        )
        water_level_m, water_level_pixels = derive_water_level_p25(
            dem_arr, dem_transform, lake_poly_utm, nodata=dem_nodata
        )

    # Build per-point records and sort by ascending bearing
    prelim_rows: list[dict[str, Any]] = []
    for local_i, orig_row_idx in enumerate(selected_indices):
        ux, uy, lat, lon = coords[local_i]
        bearing = compute_compass_bearing(ox, oy, ux, uy)
        elev_m = sample_dem_array_at_xy(dem_arr, dem_transform, ux, uy, nodata=dem_nodata)

        pt_warnings: list[str] = []
        if elev_m is None:
            err = (
                f"Source row {orig_row_idx} (UTM {ux:.1f}, {uy:.1f}) fell outside DEM "
                "or on NoData; elev_m cannot be sampled."
            )
            errors.append(err)
            pt_warnings.append(err)

        prelim_rows.append(
            {
                "source_row": orig_row_idx,
                "source_point_id": (
                    None
                    if "point_id" not in pts_sel.columns
                    else pts_sel.at[local_i, "point_id"]
                ),
                "point_type": (
                    None
                    if "point_type" not in pts_sel.columns
                    else pts_sel.at[local_i, "point_type"]
                ),
                "bearing": bearing,
                "utm_x": ux,
                "utm_y": uy,
                "lat": lat,
                "lon": lon,
                "elev_m": elev_m,
                "warnings": pt_warnings,
            }
        )

    prelim_rows.sort(key=lambda r: r["bearing"])

    # Assign C1..CN in ascending bearing order and compute lake-relative metrics
    final_rows: list[dict[str, Any]] = []
    for rank, rec in enumerate(prelim_rows, start=1):
        cid = f"C{rank}"
        rec["id"] = cid
        elev_m = rec["elev_m"]

        above_water: float | None = None
        shore_to_point: float | None = None
        zone_inner: float | None = None
        zone_outer: float | None = None

        if lake_poly_utm is not None and water_level_m is not None:
            if elev_m is not None:
                above_water = elev_m - water_level_m

            shore_xy, shore_to_point, shore_warns = compute_shoreline_intersection(
                origin_x=ox,
                origin_y=oy,
                point_x=rec["utm_x"],
                point_y=rec["utm_y"],
                bearing_deg=rec["bearing"],
                lake_poly_utm=lake_poly_utm,
                ray_extension_m=ray_extension_m,
            )
            for w in shore_warns:
                rec["warnings"].append(w)
                warnings.append(f"[{cid}] {w}")

            if shore_xy is not None and shore_to_point is not None and elev_m is not None:
                zone_inner, zone_outer, zone_warns = compute_crest_zone(
                    shore_x=shore_xy[0],
                    shore_y=shore_xy[1],
                    bearing_deg=rec["bearing"],
                    shore_to_point_m=shore_to_point,
                    crest_elev_m=elev_m,
                    dem_arr=dem_arr,
                    transform=dem_transform,
                    nodata=dem_nodata,
                    tolerance_m=zone_tolerance_m,
                    step_m=step_m,
                    max_ray_beyond_point_m=ray_extension_m,
                )
                for w in zone_warns:
                    rec["warnings"].append(w)
                    warnings.append(f"[{cid}] {w}")

        rec["above_dem_water_m"] = above_water
        rec["shore_to_point_m"] = shore_to_point
        rec["zone_inner_m"] = zone_inner
        rec["zone_outer_m"] = zone_outer
        final_rows.append(rec)

    # Write CSV with exact required columns & order
    csv_path = out_dir / f"{lake_id}_crest_points.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for r in final_rows:
            writer.writerow(
                {
                    "id": r["id"],
                    "bearing": _fmt(r["bearing"], 1),
                    "utm_x": _fmt(r["utm_x"], 1),
                    "utm_y": _fmt(r["utm_y"], 1),
                    "lat": _fmt(r["lat"], 6),
                    "lon": _fmt(r["lon"], 6),
                    "elev_m": _fmt(r["elev_m"], 1),
                    "above_dem_water_m": _fmt(r["above_dem_water_m"], 1),
                    "shore_to_point_m": _fmt(r["shore_to_point_m"], 1),
                    "zone_inner_m": _fmt(r["zone_inner_m"], 1),
                    "zone_outer_m": _fmt(r["zone_outer_m"], 1),
                }
            )

    # Write JSON report
    report: dict[str, Any] = {
        "lake_id": lake_id,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_gpkg": str(gpkg_path),
        "source_layer": layer_name,
        "total_annotated_points": total_features,
        "processed_points": len(final_rows),
        "selected_source_rows": selected_indices,
        "dem": dem_meta,
        "lake_polygon": poly_meta,
        "derived_water_level_m": (
            None if water_level_m is None else round(water_level_m, 3)
        ),
        "water_level_valid_dem_pixels": water_level_pixels,
        "processing_parameters": {
            "origin_utm_x": ox,
            "origin_utm_y": oy,
            "origin_crs": str(utm_crs),
            "water_level_percentile": 25,
            "zone_tolerance_m": zone_tolerance_m,
            "ray_step_m": step_m,
            "ray_extension_m": ray_extension_m,
        },
        "points": [
            {
                "id": r["id"],
                "source_row": r["source_row"],
                "bearing_deg": round(r["bearing"], 3),
                "elev_m": None if r["elev_m"] is None else round(r["elev_m"], 3),
                "above_dem_water_m": (
                    None
                    if r["above_dem_water_m"] is None
                    else round(r["above_dem_water_m"], 3)
                ),
                "shore_to_point_m": (
                    None
                    if r["shore_to_point_m"] is None
                    else round(r["shore_to_point_m"], 2)
                ),
                "zone_inner_m": r["zone_inner_m"],
                "zone_outer_m": r["zone_outer_m"],
                "warnings": r["warnings"],
            }
            for r in final_rows
        ],
        "warnings": warnings,
        "errors": errors,
        "csv_path": str(csv_path),
    }

    report_path = out_dir / f"{lake_id}_crest_measurements_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    logger.info("Crest-point CSV written to %s (%d points)", csv_path, len(final_rows))
    logger.info("Measurement report written to %s", report_path)
    return csv_path, report_path, report


def _parse_int_list(raw: str | None) -> list[int] | None:
    if not raw:
        return None
    return [int(tok.strip()) for tok in raw.split(",") if tok.strip() != ""]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Generate automated moraine crest-point CSV and measurement report."
    )
    ap.add_argument("--lake", default="south_lhonak", help="Lake ID from configs/lakes.yaml.")
    ap.add_argument("--gpkg", default=None, help="Path to moraine GeoPackage.")
    ap.add_argument("--layer", default="crest_points", help="Point layer name in GeoPackage.")
    ap.add_argument("--dem", default=None, help="Path to DEM GeoTIFF.")
    ap.add_argument("--stacked", default=None, help="Optional 10-band stacked GeoTIFF.")
    ap.add_argument("--lake-polygon", default=None, help="Path to 2022 Third Pole lake shapefile.")
    ap.add_argument("--origin-x", type=float, default=None, help="Fixed bearing origin UTM X.")
    ap.add_argument("--origin-y", type=float, default=None, help="Fixed bearing origin UTM Y.")
    ap.add_argument("--origin-crs", default=None, help="CRS of bearing origin (e.g. EPSG:32645).")
    ap.add_argument(
        "--select-rows",
        default=None,
        help="Comma-separated 0-based row indices to include (default: all rows).",
    )
    ap.add_argument(
        "--exclude-rows",
        default=None,
        help="Comma-separated 0-based row indices to exclude.",
    )
    ap.add_argument("--output-dir", default=None, help="Output directory for CSV and JSON report.")
    ap.add_argument("--zone-tolerance-m", type=float, default=3.0, help="Crest-zone elevation tolerance (m).")
    ap.add_argument("--step-m", type=float, default=10.0, help="DEM sampling interval along ray (m).")
    ap.add_argument(
        "--allow-missing-polygon",
        action="store_true",
        help="Emit blank lake-relative columns instead of failing if the 2022 polygon is missing.",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    csv_path, report_path, report = generate_moraine_csv(
        lake_id=args.lake,
        gpkg_path=Path(args.gpkg) if args.gpkg else None,
        layer_name=args.layer,
        dem_path=Path(args.dem) if args.dem else None,
        stacked_path=Path(args.stacked) if args.stacked else None,
        lake_polygon_path=Path(args.lake_polygon) if args.lake_polygon else None,
        origin_x=args.origin_x,
        origin_y=args.origin_y,
        origin_crs=args.origin_crs,
        select_rows=_parse_int_list(args.select_rows),
        exclude_rows=_parse_int_list(args.exclude_rows),
        output_dir=Path(args.output_dir) if args.output_dir else None,
        zone_tolerance_m=args.zone_tolerance_m,
        step_m=args.step_m,
        allow_missing_polygon=args.allow_missing_polygon,
    )
    if report["errors"]:
        for e in report["errors"]:
            logger.error("%s", e)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
