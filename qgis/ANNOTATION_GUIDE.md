# Moraine Dam Annotation & Crest-Point CSV Guide (QGIS Workflow)

> [!WARNING]
> **Remote-Sensing Interpretation Disclaimer:** All annotations, DEM-derived elevations, water levels, and crest-zone widths produced by this workflow are interpretations of satellite imagery and remotely sensed elevation models (~30 m native Copernicus GLO-30 DEM resampled to 10 m). They are **NOT** field-surveyed measurements and must not be treated as engineering safety margins.

This guide walks through the full end-to-end workflow from a fresh clone of the repository to a validated per-lake crest-point CSV (`data/labels/manual/<lake_id>/<lake_id>_crest_points.csv`) and measurement report.

---

## 1. Environment & Required External Data

1. **Create a Python virtual environment and install dependencies** (Python 3.12 recommended):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. **Configure Google Earth Engine credentials** (only needed if downloading rasters):
   - Copy `.env.example` to `.env` and fill in your credentials, and place `ServiceAccountKey.json` in the repository root.
   - Verify authentication:
     ```powershell
     python tests/test_auth.py
     ```
     *What it does:* Confirms Earth Engine authentication works before fetching imagery.
3. **Install QGIS 3.28+** (3.34+ recommended for the built-in Elevation Profile tool).
4. **Place the 2022 Third Pole Glacial Lake Inventory shapefile** (Zenodo DOI `10.5281/zenodo.8369314`, CC BY 4.0) at either:
   - `data/Third Pole/Third_Pole_Glacial Lake_2022.shp` *(plus `.dbf`, `.shx`, `.prj`)*, **or**
   - `data/external/third_pole_inventory/Third Pole/Third_Pole_Glacial Lake_2022.shp`.

   *Why it is needed:* Used to derive each lake's 25th-percentile DEM water level and shoreline-to-crest ray distances.

---

## 2. Fetch Copernicus DEM and Sentinel-2 Imagery

Run from the repository root (already-downloaded files are skipped automatically):

```powershell
# 1. Fetch Copernicus GLO-30 DEM for all lakes in configs/lakes.yaml (1 file per lake)
python src/ingestion/gee_fetch.py --lake all --sensor dem

# 2. Fetch recent post-monsoon Sentinel-2 scenes for visual context in QGIS
python src/ingestion/gee_fetch.py --lake all --sensor s2 --start 2023-09-01 --end 2023-12-31
```

- *What it does:* Downloads `data/raw/<lake_id>/dem/dem.tif` and `data/raw/<lake_id>/s2/<YYYY-MM-DD>.tif` for all 13 lakes defined in `configs/lakes.yaml`.
- To fetch a single lake instead, replace `--lake all` with `--lake <lake_id>` (e.g. `--lake south_lhonak`).

---

## 3. Prepare QGIS Projects & Empty Spatial GeoPackages

**Single lake:**
```powershell
python src/labeling/qgis_moraine_prep.py --lake south_lhonak
```

**All 13 lakes at once (Windows PowerShell):**
```powershell
powershell -ExecutionPolicy Bypass -File scripts\prep_all_moraine_qgis.ps1
```

- *What it does:*
  - Detects each lake's UTM CRS from its rasters (e.g. `EPSG:32645` for South Lhonak).
  - Generates a DEM hillshade at `data/labels/manual/<lake_id>/working/<lake_id>_hillshade.tif`.
  - Creates a 3-layer spatial GeoPackage at `data/labels/manual/<lake_id>/<lake_id>_moraine.gpkg` with concrete geometry types (`dam_footprint`: Polygon, `crest_line`: LineString, `crest_points`: Point) and validates them via OGR/SQLite.
  - Writes a pre-styled QGIS project file at `qgis/<lake_id>_annotation.qgz` with attribute form dropdowns and defaults.
- *Safe re-runs:* Existing valid GeoPackages are preserved. Pass `--force-recreate` (or `-ForceRecreate` on the PowerShell script) only if you want to rebuild a GeoPackage; a timestamped `.backup_<YYYYMMDD_HHMMSS>.gpkg` copy is created first.

---

## 4. Digitize & Save in QGIS

1. **Open** `qgis/<lake_id>_annotation.qgz` in QGIS.
   - **Do not change the CRS** of the three vector layers (leave them in their UTM CRS).
   - *(Optional)* Add `data/Third Pole/Third_Pole_Glacial Lake_2022.shp` for visual reference of the 2022 shoreline, and generate 10 m contours from the DEM (**Raster → Extraction → Contour**, interval `10.0`).
2. **Digitize `dam_footprint`** (`<lake_id>_dam_footprint`, Polygon):
   - Toggle Editing → Add Polygon Feature → trace the terminal moraine footprint (shoreline contact to downstream toe, abutment to abutment).
   - Fill in `annotation_id` (e.g. `sl_dam_01`), `lake_id` (pre-filled), `confidence` (`1` High / `2` Medium / `3` Low), and `notes`.
3. **Digitize `crest_line`** (`<lake_id>_crest_line`, LineString):
   - Toggle Editing → Add Line Feature → trace the highest continuous ridge along the terminal moraine crest from one lateral abutment to the other.
   - Fill in `annotation_id` (e.g. `sl_crest_01`), `lake_id`, `confidence`, and `notes`.
4. **Place `crest_points`** (`<lake_id>_crest_points`, Point):
   - Toggle Editing → Add Point Feature → place points along the moraine crest (any number of points is supported; typically 5–10 spanning the crest).
   - Use **View → Panels → Elevation Profile** along `crest_line` on the DEM to locate the single lowest point on the crest (not a DEM pit inside the lake or down a gully) and mark **exactly one** point as `point_type = lowest_saddle`.
   - Use `crest_endpoint`, `local_depression`, or `representative_crest` for the remaining points.
   - Fill in unique `point_id`s (e.g. `sl_cp_01`, `sl_cp_02`, …), `lake_id`, `point_type`, `confidence`, optional `notes`, and leave `elevation_m` blank (it is sampled automatically in Step 5).
5. **Save edits:**
   - Click **Save Layer Edits** and **Toggle Editing OFF** on all three layers so edits flush into `data/labels/manual/<lake_id>/<lake_id>_moraine.gpkg`.
   - You do **not** need to export any extra files from QGIS.

---

## 5. Generate the Crest-Point CSV & Measurement Report

Run from the repository root:

```powershell
python -m src.labeling.generate_moraine_csv --lake south_lhonak
```

*(Replace `south_lhonak` with any `<lake_id>` from `configs/lakes.yaml`.)*

- *What it does:*
  - Reads `crest_points` from `data/labels/manual/<lake_id>/<lake_id>_moraine.gpkg` **without modifying the GeoPackage**.
  - Resamples `data/raw/<lake_id>/dem/dem.tif` to the canonical 10 m UTM grid using `src/preprocessing/coregister_stack.py` (or uses `data/interim/<lake_id>/stacked/*.tif` if present).
  - Computes compass bearings clockwise from north (`0–360°`) from the bearing origin (`618880, 3088400` in `EPSG:32645` for South Lhonak; the lake's `configs/lakes.yaml` centroid in UTM by default for other lakes), sorts points in ascending bearing order, and assigns `C1, C2, ...`.
  - Samples the 10 m DEM at each crest point (`elev_m`), reporting errors rather than zeroing NoData/out-of-bounds pixels.
  - Derives the flat lake water level as the **25th percentile** of valid 10 m DEM pixel centres inside the 2022 Third Pole polygon (`above_dem_water_m = elev_m - water_level`).
  - Intersects each bearing ray with the 2022 shoreline (`shore_to_point_m`) and samples the 10 m DEM every 10 m along the ray to find the contiguous `±3 m` crest zone containing the crest point (`zone_inner_m`, `zone_outer_m`).
- *Outputs written to `data/labels/manual/<lake_id>/`:*
  - `<lake_id>_crest_points.csv` with exact columns:
    `id,bearing,utm_x,utm_y,lat,lon,elev_m,above_dem_water_m,shore_to_point_m,zone_inner_m,zone_outer_m`
  - `<lake_id>_crest_measurements_report.json` recording DEM/polygon provenance, derived water level, valid pixel count, per-point bearings, and any warnings/errors.

### Useful Optional Flags
- **Custom bearing origin** (useful for elongated/curved lakes where the `lakes.yaml` centroid isn't ideal):
  ```powershell
  python -m src.labeling.generate_moraine_csv --lake <lake_id> --origin-x <UTM_X> --origin-y <UTM_Y>
  ```
- **Explicit point selection** (by default all annotated points are processed; never silently dropped):
  ```powershell
  python -m src.labeling.generate_moraine_csv --lake <lake_id> --exclude-rows 4
  python -m src.labeling.generate_moraine_csv --lake <lake_id> --select-rows 0,1,2,3,5,6,7,8
  ```
- **Custom Third Pole shapefile path** or **run without polygon** (leaves the 4 lake-relative columns blank instead of failing):
  ```powershell
  python -m src.labeling.generate_moraine_csv --lake <lake_id> --lake-polygon path/to/Third_Pole_Glacial Lake_2022.shp
  python -m src.labeling.generate_moraine_csv --lake <lake_id> --allow-missing-polygon
  ```

---

## 6. Optional: Validate GeoPackage & Update `configs/lakes.yaml` (Milestone 7)

To also populate `elevation_m` inside the GeoPackage, validate all three layers (`dam_footprint`, `crest_line`, `crest_points`), and produce a `configs/lakes.yaml` patch:

```powershell
python src/labeling/qgis_export_helper.py `
    --lake south_lhonak `
    --moraine-gpkg data/labels/manual/south_lhonak/south_lhonak_moraine.gpkg `
    --dem data/raw/south_lhonak/dem/dem.tif `
    --extract-dem `
    --save-extracted-gpkg
```

- *What it does:* Writes `<lake_id>_annotation_report.json`, `<lake_id>_annotation_metadata.json`, and `<lake_id>_lakes_patch.yaml` under `data/labels/manual/<lake_id>/`.
- Once `valid: true` in the report, re-run with `--apply-to-lakes-yaml` to surgically update only that lake's `crest_points:` and `moraine_annotation:` entries in `configs/lakes.yaml` while preserving all comments and other lakes.

---

## 7. Running Unit Tests

```powershell
pytest tests/test_generate_moraine_csv.py tests/test_dem_sampling.py tests/test_moraine_validation.py tests/test_qgis_moraine_prep.py -v
```

- *What it does:* Runs synthetic-data unit tests covering CRS transforms, bearing ordering, DEM/NoData sampling, 25th-percentile water level, shoreline intersection, `±3 m` crest-zone detection, GeoPackage spatial validation, and CSV schema compliance (no real satellite rasters required).
