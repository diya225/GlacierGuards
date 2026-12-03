"""Synthetic-data unit tests for src/labeling/generate_moraine_csv.py."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from pyproj import Transformer
from rasterio.transform import from_origin
from shapely.geometry import Point, Polygon

from src.labeling.generate_moraine_csv import (
    CSV_COLUMNS,
    compute_compass_bearing,
    compute_crest_zone,
    compute_shoreline_intersection,
    derive_water_level_p25,
    generate_moraine_csv,
    resolve_point_coordinates,
    sample_dem_array_at_xy,
)


def test_bearing_calculation_with_fixed_origin() -> None:
    # Prompt example: origin (618880, 3088400), point (619148, 3088633) -> ~49 deg
    b_ex = compute_compass_bearing(618880.0, 3088400.0, 619148.0, 3088633.0)
    assert b_ex == pytest.approx(49.0, abs=0.1)

    # Cardinal directions
    assert compute_compass_bearing(0.0, 0.0, 0.0, 100.0) == pytest.approx(0.0, abs=1e-6)
    assert compute_compass_bearing(0.0, 0.0, 100.0, 0.0) == pytest.approx(90.0, abs=1e-6)
    assert compute_compass_bearing(0.0, 0.0, 0.0, -100.0) == pytest.approx(180.0, abs=1e-6)
    assert compute_compass_bearing(0.0, 0.0, -100.0, 0.0) == pytest.approx(270.0, abs=1e-6)


def test_epsg4326_to_32645_and_crs_mismatch_handling() -> None:
    t = Transformer.from_crs("EPSG:32645", "EPSG:4326", always_xy=True)
    lon, lat = t.transform(619148.0, 3088633.0)

    # Standard EPSG:4326 GeoDataFrame
    gdf_4326 = gpd.GeoDataFrame(geometry=[Point(lon, lat)], crs="EPSG:4326")
    coords, warns = resolve_point_coordinates(gdf_4326, "EPSG:32645", lake_lon=88.1976, lake_lat=27.9124)
    assert warns == []
    ux, uy, out_lat, out_lon = coords[0]
    assert ux == pytest.approx(619148.0, abs=0.01)
    assert uy == pytest.approx(3088633.0, abs=0.01)
    assert out_lat == pytest.approx(lat, abs=1e-6)
    assert out_lon == pytest.approx(lon, abs=1e-6)

    # Mismatch case: lon/lat degrees stored in a table claiming EPSG:32645
    gdf_mismatch = gpd.GeoDataFrame(geometry=[Point(lon, lat)], crs="EPSG:32645")
    coords2, warns2 = resolve_point_coordinates(gdf_mismatch, "EPSG:32645", lake_lon=88.1976, lake_lat=27.9124)
    assert len(warns2) == 1
    assert "CRS mismatch" in warns2[0]
    assert coords2[0][0] == pytest.approx(619148.0, abs=0.01)
    assert coords2[0][1] == pytest.approx(3088633.0, abs=0.01)


def test_dem_sampling_and_nodata_handling() -> None:
    arr = np.full((10, 10), 5200.0, dtype=np.float32)
    arr[2, 3] = 5215.5
    arr[4, 4] = -9999.0
    arr[5, 5] = np.nan
    transform = from_origin(618000.0, 3089000.0, 10.0, 10.0)

    assert sample_dem_array_at_xy(arr, transform, 618035.0, 3088975.0) == pytest.approx(5215.5)
    assert sample_dem_array_at_xy(arr, transform, 618045.0, 3088955.0) is None  # NoData
    assert sample_dem_array_at_xy(arr, transform, 618055.0, 3088945.0) is None  # NaN
    assert sample_dem_array_at_xy(arr, transform, 617000.0, 3088975.0) is None  # Out of bounds


def test_water_level_25th_percentile_excludes_nodata() -> None:
    # 10x10 grid at 10 m resolution: origin (618000, 3089000) -> x in [618000, 618100], y in [3088900, 3089000]
    arr = np.full((10, 10), 5250.0, dtype=np.float32)
    # Polygon covers rows 2..5 (4 rows) x cols 2..5 (4 cols) = 16 pixels
    # Set 12 valid values: 5200..5211, and 4 NoData pixels
    vals = [5200.0 + i for i in range(12)]
    k = 0
    for r in range(2, 6):
        for c in range(2, 6):
            if k < 12:
                arr[r, c] = vals[k]
                k += 1
            else:
                arr[r, c] = -9999.0

    transform = from_origin(618000.0, 3089000.0, 10.0, 10.0)
    poly = Polygon([
        (618020.0, 3088940.0),
        (618060.0, 3088940.0),
        (618060.0, 3088980.0),
        (618020.0, 3088980.0),
    ])

    wl, n_px = derive_water_level_p25(arr, transform, poly, nodata=-9999.0)
    assert n_px == 12
    assert wl == pytest.approx(float(np.percentile(vals, 25)), abs=1e-4)


def test_shoreline_intersection_and_shore_to_point_distance() -> None:
    # Square lake centred at (618880, 3088400), half-width 100 m -> east shore at x=618980
    lake_poly = Polygon([
        (618780.0, 3088300.0),
        (618980.0, 3088300.0),
        (618980.0, 3088500.0),
        (618780.0, 3088500.0),
    ])

    # Bearing 90° (due east) to point at x=619130 (150 m past east shore)
    shore_xy, dist, warns = compute_shoreline_intersection(
        618880.0, 3088400.0, 619130.0, 3088400.0, 90.0, lake_poly
    )
    assert warns == []
    assert shore_xy[0] == pytest.approx(618980.0, abs=1e-4)
    assert shore_xy[1] == pytest.approx(3088400.0, abs=1e-4)
    assert dist == pytest.approx(150.0, abs=1e-4)

    # Edge case: point inside lake -> no shoreline crossing between origin and point
    shore_xy2, dist2, warns2 = compute_shoreline_intersection(
        618880.0, 3088400.0, 618920.0, 3088400.0, 90.0, lake_poly
    )
    assert shore_xy2 is None
    assert dist2 is None
    assert len(warns2) == 1


def test_crest_zone_contiguous_detection_and_edge_cases() -> None:
    # 1D east-west strip: 1 row x 40 cols at 10 m, x in [618980, 619380], y in [3088395, 3088405]
    # Crest point at s = 150 m (col 15), elev = 5220.0
    # Qualifying (±3 m) in cols 10..20 (s = 100..200 m), PLUS a disconnected patch in cols 25..28
    arr = np.full((1, 40), 5200.0, dtype=np.float32)
    arr[0, 10:21] = 5220.0  # contiguous qualifying interval: 100 m to 200 m
    arr[0, 25:29] = 5220.0  # disconnected patch that must NOT be selected
    transform = from_origin(618980.0, 3088405.0, 10.0, 10.0)

    z_in, z_out, warns = compute_crest_zone(
        shore_x=618985.0,
        shore_y=3088400.0,
        bearing_deg=90.0,
        shore_to_point_m=150.0,
        crest_elev_m=5220.0,
        dem_arr=arr,
        transform=transform,
        tolerance_m=3.0,
        step_m=10.0,
    )
    assert z_in == pytest.approx(100.0)
    assert z_out == pytest.approx(200.0)
    assert warns == []

    # NoData gap inside the ridge breaks contiguity
    arr_gap = arr.copy()
    arr_gap[0, 18] = -9999.0
    z_in2, z_out2, warns2 = compute_crest_zone(
        shore_x=618985.0,
        shore_y=3088400.0,
        bearing_deg=90.0,
        shore_to_point_m=150.0,
        crest_elev_m=5220.0,
        dem_arr=arr_gap,
        transform=transform,
    )
    assert z_in2 == pytest.approx(100.0)
    assert z_out2 == pytest.approx(170.0)
    assert any("NoData gap" in w for w in warns2)

    # Picked point itself does not qualify
    z_in3, z_out3, warns3 = compute_crest_zone(
        shore_x=618985.0,
        shore_y=3088400.0,
        bearing_deg=90.0,
        shore_to_point_m=150.0,
        crest_elev_m=5250.0,  # far from 5220
        dem_arr=arr,
        transform=transform,
    )
    assert z_in3 is None
    assert z_out3 is None
    assert any("does not qualify" in w for w in warns3)


def _create_synthetic_pipeline_inputs(tmp_path: Path, n_points: int = 9) -> tuple[Path, Path, Path]:
    """Create synthetic 10 m UTM DEM, 2022 lake polygon, and N-point GeoPackage."""
    ox, oy = 618880.0, 3088400.0
    # 10 m UTM DEM covering [618300, 619500] x [3087900, 3089100] (120 x 120 px)
    dem_arr = np.full((120, 120), 5200.0, dtype=np.float32)
    transform = from_origin(618300.0, 3089100.0, 10.0, 10.0)

    # Put a 5222 m moraine ring at radius 250..370 m from origin
    rows, cols = np.indices((120, 120))
    xs = 618300.0 + (cols + 0.5) * 10.0
    ys = 3089100.0 - (rows + 0.5) * 10.0
    r = np.hypot(xs - ox, ys - oy)
    dem_arr[(xs >= ox) & (r >= 120.0) & (r < 250.0)] = 5205.0
    dem_arr[(xs >= ox) & (r >= 250.0) & (r <= 370.0)] = 5222.0
    dem_arr[(xs >= ox) & (r > 370.0)] = 5205.0

    dem_path = tmp_path / "synthetic_dem_10m.tif"
    with rasterio.open(
        dem_path,
        "w",
        driver="GTiff",
        height=120,
        width=120,
        count=1,
        dtype="float32",
        crs="EPSG:32645",
        transform=transform,
        nodata=-9999.0,
    ) as dst:
        dst.write(dem_arr, 1)

    # Lake polygon: circle of radius 120 m centred on origin (also contains south_lhonak lat/lon if shifted?
    # Let's include both origin and south_lhonak centroid (617843, 3087856) or use a generous polygon)
    t_to_utm = Transformer.from_crs("EPSG:4326", "EPSG:32645", always_xy=True)
    sl_x, sl_y = t_to_utm.transform(88.1976, 27.9124)
    # Build polygon covering west side (sl_x, sl_y) up to radius 120 m around origin
    lake_poly_utm = Point(ox, oy).buffer(120.0).union(
        Polygon([
            (sl_x - 200.0, sl_y - 200.0),
            (ox, oy - 120.0),
            (ox, oy + 120.0),
            (sl_x - 200.0, sl_y + 200.0),
        ])
    )
    poly_gdf = gpd.GeoDataFrame(
        {"ID_L": [4272], "Area_2022": [1.67]},
        geometry=[lake_poly_utm],
        crs="EPSG:32645",
    ).to_crs("EPSG:4326")
    poly_path = tmp_path / "Third_Pole_Glacial Lake_2022.shp"
    poly_gdf.to_file(poly_path)

    # Create N crest points at radius 310 m with unsorted bearings (between 50° and 130°)
    bearings = np.linspace(130.0, 50.0, n_points)  # intentionally descending to test sorting
    t_to_4326 = Transformer.from_crs("EPSG:32645", "EPSG:4326", always_xy=True)
    geoms = []
    for b in bearings:
        rad = np.radians(b)
        px = ox + 310.0 * np.sin(rad)
        py = oy + 310.0 * np.cos(rad)
        lon, lat = t_to_4326.transform(px, py)
        geoms.append(Point(lon, lat))

    pts_gdf = gpd.GeoDataFrame(
        {
            "point_id": [f"p{i}" for i in range(n_points)],
            "lake_id": ["south_lhonak"] * n_points,
            "point_type": ["representative_crest"] * n_points,
            "confidence": [2] * n_points,
            "elevation_m": [np.nan] * n_points,
            "notes": [""] * n_points,
        },
        geometry=geoms,
        crs="EPSG:4326",
    )
    gpkg_path = tmp_path / "south_lhonak_moraine.gpkg"
    pts_gdf.to_file(gpkg_path, layer="crest_points", driver="GPKG")
    return gpkg_path, dem_path, poly_path


def test_end_to_end_9_points_vs_8_points_and_csv_schema(tmp_path: Path) -> None:
    gpkg_path, dem_path, poly_path = _create_synthetic_pipeline_inputs(tmp_path, n_points=9)

    # Default: all 9 points processed (never silently discarded)
    csv_path, report_path, report = generate_moraine_csv(
        lake_id="south_lhonak",
        gpkg_path=gpkg_path,
        dem_path=dem_path,
        lake_polygon_path=poly_path,
        output_dir=tmp_path / "out_9",
    )
    assert report["processed_points"] == 9
    assert report["derived_water_level_m"] == pytest.approx(5200.0, abs=1.0)
    assert report["water_level_valid_dem_pixels"] > 100

    with open(csv_path, encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == CSV_COLUMNS
        rows = list(reader)

    assert len(rows) == 9
    assert [r["id"] for r in rows] == [f"C{i}" for i in range(1, 10)]
    bearings = [float(r["bearing"]) for r in rows]
    assert bearings == sorted(bearings)
    # Radius 310 m - lake radius 120 m = 190 m shore_to_point_m
    assert float(rows[0]["shore_to_point_m"]) == pytest.approx(190.0, abs=2.0)
    assert float(rows[0]["elev_m"]) == pytest.approx(5222.0, abs=0.2)
    assert float(rows[0]["above_dem_water_m"]) == pytest.approx(22.0, abs=1.0)
    # Crest ring 250..370 m -> relative to shore at 120 m: zone_inner ~130 m, zone_outer ~250 m
    assert float(rows[0]["zone_inner_m"]) == pytest.approx(130.0, abs=15.0)
    assert float(rows[0]["zone_outer_m"]) == pytest.approx(250.0, abs=15.0)

    # Explicit exclusion to select 8 points (C1..C8)
    csv_path_8, _, report_8 = generate_moraine_csv(
        lake_id="south_lhonak",
        gpkg_path=gpkg_path,
        dem_path=dem_path,
        lake_polygon_path=poly_path,
        exclude_rows=[4],
        output_dir=tmp_path / "out_8",
    )
    assert report_8["processed_points"] == 8
    with open(csv_path_8, encoding="utf-8") as fh:
        rows_8 = list(csv.DictReader(fh))
    assert [r["id"] for r in rows_8] == [f"C{i}" for i in range(1, 9)]


def test_missing_polygon_explicit_dependency(tmp_path: Path) -> None:
    gpkg_path, dem_path, _ = _create_synthetic_pipeline_inputs(tmp_path, n_points=3)
    missing_poly = tmp_path / "does_not_exist.shp"

    with pytest.raises(FileNotFoundError):
        generate_moraine_csv(
            lake_id="south_lhonak",
            gpkg_path=gpkg_path,
            dem_path=dem_path,
            lake_polygon_path=missing_poly,
            output_dir=tmp_path / "out_fail",
        )

    # With allow_missing_polygon=True: generates non-lake columns cleanly and leaves lake-relative columns blank
    csv_path, _, report = generate_moraine_csv(
        lake_id="south_lhonak",
        gpkg_path=gpkg_path,
        dem_path=dem_path,
        lake_polygon_path=missing_poly,
        output_dir=tmp_path / "out_partial",
        allow_missing_polygon=True,
    )
    assert report["derived_water_level_m"] is None
    with open(csv_path, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 3
    assert rows[0]["elev_m"] != ""
    assert rows[0]["above_dem_water_m"] == ""
    assert rows[0]["shore_to_point_m"] == ""
    assert rows[0]["zone_inner_m"] == ""
    assert rows[0]["zone_outer_m"] == ""
