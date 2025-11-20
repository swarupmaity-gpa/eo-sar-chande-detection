#!/usr/bin/env python3
"""
change_detection_fusion.py

Sentinel-1 + Sentinel-2 fused vegetation change detection pipeline
Optimized to reduce time complexity and unnecessary reprojections.

Features:
- AOI cleaning & validation
- Picks one image from each year (2019 and 2024), closest to mid-year and full AOI coverage
- Coverage check: image footprint must fully cover AOI (threshold)
- Lazy loading with odc.stac.load (dask-friendly)
- Reproject & resample to a single target grid (S2 grid preferred)
- Compute NDVI, ΔNDVI, ΔSAR, fused classification
- Save outputs as COG and PNG
- Visualizations at each step
"""
import argparse
import logging
from pathlib import Path
import json
from datetime import datetime
import numpy as np
import pandas as pd
import xarray as xr
import geopandas as gpd
from shapely.geometry import shape, mapping, box
from shapely.ops import transform
import pyproj
from pystac_client import Client
from odc.stac import load
import odc.geo.xr  # write_cog
import rioxarray  # registers rio accessor
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning)

# -----------------------
# Config / Logging
# -----------------------
LOG_FMT = "%(asctime)s [%(levelname)s] %(message)s"
logging.basicConfig(level=logging.INFO, format=LOG_FMT)
logger = logging.getLogger("change_fusion")

# -----------------------
# Utilities: Geometry
# -----------------------
def load_aoi(aoi_path: Path):
    if not aoi_path.exists():
        raise FileNotFoundError(aoi_path)
    gdf = gpd.read_file(str(aoi_path))
    if gdf.empty:
        raise ValueError("AOI file is empty")
    geom = gdf.geometry.unary_union
    if not geom.is_valid:
        try:
            geom = geom.buffer(0)
        except Exception as e:
            logger.warning(f"AOI buffer(0) failed: {e}")
    if gdf.crs and gdf.crs.to_string() != "EPSG:4326":
        try:
            geom = gpd.GeoSeries([geom], crs=gdf.crs).to_crs("EPSG:4326").iloc[0]
        except Exception as e:
            logger.warning(f"Reproject to EPSG:4326 failed: {e}")
    return mapping(geom)

def remove_duplicate_consecutive_coords(geom_json):
    geom = shape(geom_json)
    if geom.geom_type.startswith("Polygon"):
        exterior = list(geom.exterior.coords)
        cleaned = [exterior[0]]
        for c in exterior[1:]:
            if c != cleaned[-1]:
                cleaned.append(c)
        if cleaned[0] != cleaned[-1]:
            cleaned.append(cleaned[0])
        from shapely.geometry import Polygon
        return mapping(Polygon(cleaned))
    return geom_json

def geom_area_m2(geom_json):
    g = shape(geom_json)
    gdf = gpd.GeoDataFrame({"geometry": [g]}, crs="EPSG:4326").to_crs("EPSG:3857")
    return float(gdf.geometry.iloc[0].area)

# -----------------------
# STAC helpers
# -----------------------
def connect_stac(url):
    logger.info(f"Connecting to STAC endpoint: {url}")
    return Client.open(url)

def find_collection(client, keyword):
    for c in client.get_all_collections():
        cid = (c.id or "").lower()
        title = (c.title or "").lower()
        if keyword.lower() in cid or keyword.lower() in title:
            return c.id
    return None

def ensure_same_crs(da: xr.DataArray, aoi_geom, aoi_crs="EPSG:4326"):
    if getattr(da.rio, "crs", None) != aoi_crs:
        da = da.rio.write_crs(da.rio.crs or "EPSG:4326")
        da = da.rio.reproject(aoi_crs)
    return da

def check_aoi_coverage(da: xr.DataArray, aoi_geom, tol=0.99):
    try:
        da_bounds = box(*da.rio.bounds())
        aoi_shape = shape(aoi_geom)
        intersection_area = da_bounds.intersection(aoi_shape).area
        aoi_area = aoi_shape.area
        coverage = intersection_area / aoi_area
        return coverage >= tol
    except Exception as e:
        print(f"[Coverage check error] {e}")
        return False

def pick_closest_to_midyear(items, year):
    if not items:
        return None
    mid = datetime(year, 7, 1)
    def item_time(i):
        try:
            return pd.to_datetime(i.properties.get("datetime") or i.properties.get("start_datetime") or i.datetime)
        except Exception:
            try:
                return pd.to_datetime(i.datetime)
            except Exception:
                return None
    items_with_time = [(i, item_time(i)) for i in items if item_time(i) is not None]
    if not items_with_time:
        return None
    items_with_time.sort(key=lambda it: abs(it[1].tz_localize(None) - mid))
    return items_with_time[0][0]

def item_fully_covers_aoi(item, aoi_geom_json, tolerance=0.99):
    try:
        item_geom = shape(item.geometry)
        aoi_geom = shape(aoi_geom_json)
    except Exception as e:
        logger.warning(f"Geometry parse error: {e}")
        return False
    inter = aoi_geom.intersection(item_geom)
    if inter.is_empty:
        return False
    aoi_area = geom_area_m2(aoi_geom_json)
    inter_area = geom_area_m2(mapping(inter))
    logger.debug(f"AOI area m2: {aoi_area:.1f}, intersection area m2: {inter_area:.1f}")
    return inter_area >= (aoi_area * tolerance)

# -----------------------
# Loading functions
# -----------------------
def load_sentinel2(item, aoi_geom_json, bands=["red","nir"], chunks=None):
    logger.info(f"Loading S2 item {item.id} bands {bands}")
    ds = load([item], geopolygon=aoi_geom_json, bands=bands, chunks=chunks or {})
    return ds

def load_sentinel1(item, aoi_geom_json, bands=None, chunks=None):
    logger.info(f"Loading S1 item {item.id}")
    ds = load([item], geopolygon=aoi_geom_json, bands=bands, chunks=chunks or {})
    return ds

def ensure_2d(da: xr.DataArray) -> xr.DataArray:
    if "time" in da.dims:
        try:
            da = da.isel(time=0)
        except Exception:
            da = da.isel({da.dims[0]: 0})
    return da.squeeze()

def compute_ndvi(ds):
    if "nir" not in ds.data_vars or "red" not in ds.data_vars:
        raise ValueError("S2 dataset must have 'nir' and 'red' bands")
    nir = ensure_2d(ds["nir"]).astype("float32")
    red = ensure_2d(ds["red"]).astype("float32")
    denom = (nir + red)
    ndvi = xr.where(denom != 0, (nir - red) / denom, np.nan)
    ndvi = ndvi.where(np.isfinite(ndvi), np.nan)
    ndvi.name = "ndvi"
    return ndvi

def convert_sar_to_db(ds, varname=None):
    if varname is None:
        for v in ["vv", "vh", "sigma0_vv", "sigma0_vh", "sigma0", "beta0"]:
            if v in ds.data_vars:
                varname = v
                break
    if varname is None:
        raise ValueError("No SAR variable found in dataset")
    arr = ensure_2d(ds[varname]).astype("float32")
    arr_pos = arr.where(arr > 0)
    db = xr.apply_ufunc(lambda x: 10.0 * np.log10(x), arr_pos, dask="allowed", output_dtypes=[arr_pos.dtype])
    db = db.where(np.isfinite(db), np.nan)
    db.name = f"{varname}_dB"
    return db

def reproject_match_safe(src_da: xr.DataArray, tgt_da: xr.DataArray):
    if getattr(tgt_da.rio, "crs", None) is None:
        raise RuntimeError("Target DataArray has no CRS")
    if getattr(src_da.rio, "crs", None) is None:
        src_da = src_da.rio.write_crs("EPSG:4326")
    try:
        out = src_da.rio.reproject_match(tgt_da)
    except Exception as e:
        logger.warning(f"reproject_match failed: {e} -- attempting fallback")
        try:
            res = abs(float(tgt_da.rio.resolution()[0]))
            out = src_da.rio.reproject(tgt_da.rio.crs, resolution=res)
        except Exception as e2:
            logger.error(f"Fallback reprojection failed: {e2}")
            raise
    return out

def visualize_step(da, name):
    if da is not None:
        try:
            plt.figure(figsize=(6,6))
            plt.title(name)
            plt.imshow(da.values, cmap='RdYlGn')
            plt.colorbar()
            plt.axis('off')
            plt.show()
        except Exception as e:
            logger.warning(f"Failed to plot {name}: {e}")

# -----------------------
# Analysis: change + fusion
# -----------------------
def compute_changes_and_fusion(ndvi_before, ndvi_after, sar_before_db=None, sar_after_db=None,
                               ndvi_thresh=0.2, sar_thresh_db=2.0):
    results = {}
    nb = ensure_2d(ndvi_before)
    na = ensure_2d(ndvi_after)
    nb, na = xr.align(nb, na, join="inner")
    delta_ndvi = na - nb
    delta_ndvi.name = "delta_ndvi"
    results["delta_ndvi"] = delta_ndvi

    delta_sar_db = None
    if sar_before_db is not None and sar_after_db is not None:
        sb = ensure_2d(sar_before_db)
        sa = ensure_2d(sar_after_db)
        sb, sa = xr.align(sb, sa, join="inner")
        delta_sar_db = sa - sb
        delta_sar_db.name = "delta_sar_db"
        results["delta_sar_db"] = delta_sar_db

    try:
        ndv = delta_ndvi.values
        cls = np.zeros_like(ndv, dtype=np.int8)
        nan_mask = ~np.isfinite(ndv)
        loss_mask = (ndv <= -ndvi_thresh) & (~nan_mask)
        gain_mask = (ndv >= ndvi_thresh) & (~nan_mask)
        cls[loss_mask] = 1
        cls[gain_mask] = 2
        if delta_sar_db is not None:
            dsb = delta_sar_db.reindex_like(delta_ndvi).values
            disturbance_mask = loss_mask & (dsb >= sar_thresh_db)
            cls[disturbance_mask] = 3
        cls = np.where(nan_mask, -1, cls)
    except Exception as e:
        logger.warning(f"Classification failed: {e}")
        cls = None
    results["classification"] = cls
    return results

# -----------------------
# Save helpers
# -----------------------
def save_cog(xobj, outpath: Path, name="layer"):
    outpath.parent.mkdir(parents=True, exist_ok=True)
    try:
        odc.geo.xr.write_cog(xobj, fname=str(outpath), overwrite=True)
        logger.info(f"Wrote COG: {outpath}")
        return True
    except Exception as e:
        logger.error(f"Failed to write COG {outpath}: {e}")
        return False

def save_png(da, outpath: Path, cmap="bwr", title=None):
    outpath.parent.mkdir(parents=True, exist_ok=True)
    try:
        arr = da.values
        plt.figure(figsize=(8,6))
        plt.imshow(arr, cmap=cmap)
        plt.colorbar()
        if title:
            plt.title(title)
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(str(outpath), dpi=150)
        plt.close()
        logger.info(f"Wrote PNG: {outpath}")
        return True
    except Exception as e:
        logger.error(f"Failed to write PNG {outpath}: {e}")
        return False

# -----------------------
# Main pipeline
# -----------------------
def run_pipeline(
    stac_url,
    aoi_path,
    outdir,
    s1_collection_keyword="sentinel-1",
    s2_collection_keyword="sentinel-2-l2a",
    year_a=2019,
    year_b=2024,
    coverage_tol=0.99,
    ndvi_thresh=0.2,
    sar_thresh_db=2.0,
    dask_chunks=None
):
    outdir = Path(outdir)
    aoi_geom = load_aoi(Path(aoi_path))
    aoi_geom = remove_duplicate_consecutive_coords(aoi_geom)
    aoi_area = geom_area_m2(aoi_geom)
    logger.info(f"AOI area (m2): {aoi_area:.1f}")

    client = connect_stac(stac_url)
    s1_col = find_collection(client, s1_collection_keyword) or "sentinel-1"
    s2_col = find_collection(client, s2_collection_keyword) or "sentinel-2-l2a"
    logger.info(f"Using S1 collection: {s1_col}  S2 collection: {s2_col}")

    # Search and pick items with full AOI coverage
    def search_pick_full_coverage(collection_id, year, sensor="S2"):
        dt = f"{year}-01-01/{year}-12-31"
        search = client.search(collections=[collection_id], intersects=aoi_geom, datetime=dt)
        items = list(search.get_items())
        logger.info(f"Found {len(items)} {sensor} items for {year}")
        if not items:
            return None
        items_sorted = sorted(items, key=lambda it: (float(it.properties.get("eo:cloud_cover") or 100.0), pd.to_datetime(it.properties.get("datetime") or it.datetime)))
        for it in items_sorted:
            if item_fully_covers_aoi(it, aoi_geom, tolerance=coverage_tol):
                return it
        logger.warning(f"No {sensor} item fully covers AOI for year {year}")
        return None

    s2_item_a = search_pick_full_coverage(s2_col, year_a, sensor="S2")
    s2_item_b = search_pick_full_coverage(s2_col, year_b, sensor="S2")
    s1_item_a = search_pick_full_coverage(s1_col, year_a, sensor="S1")
    s1_item_b = search_pick_full_coverage(s1_col, year_b, sensor="S1")

    if (s2_item_a is None or s2_item_b is None) and (s1_item_a is None or s1_item_b is None):
        logger.error("Not enough data to perform change detection")
        return

    # Load datasets
    ndvi_a = ndvi_b = None
    sar_db_a = sar_db_b = None

    if s2_item_a and s2_item_b:
        ds_s2_a = load_sentinel2(s2_item_a, aoi_geom, bands=["red","nir"], chunks=dask_chunks)
        ds_s2_b = load_sentinel2(s2_item_b, aoi_geom, bands=["red","nir"], chunks=dask_chunks)
        ndvi_a = compute_ndvi(ds_s2_a)
        ndvi_b = compute_ndvi(ds_s2_b)
        ndvi_a = ensure_same_crs(ndvi_a, aoi_geom)
        ndvi_b = ensure_same_crs(ndvi_b, aoi_geom)
        visualize_step(ndvi_a, "NDVI Before")
        visualize_step(ndvi_b, "NDVI After")

    if s1_item_a and s1_item_b:
        ds_s1_a = load_sentinel1(s1_item_a, aoi_geom, chunks=dask_chunks)
        ds_s1_b = load_sentinel1(s1_item_b, aoi_geom, chunks=dask_chunks)
        sar_db_a = convert_sar_to_db(ds_s1_a)
        sar_db_b = convert_sar_to_db(ds_s1_b)
        sar_db_a = ensure_same_crs(sar_db_a, aoi_geom)
        sar_db_b = ensure_same_crs(sar_db_b, aoi_geom)
        visualize_step(sar_db_a, "SAR Before (dB)")
        visualize_step(sar_db_b, "SAR After (dB)")

    # Select target grid:
    # Prefer S2 NDVI grid as target for fusion (higher spatial resolution ideally).
    target_da = None
    if ndvi_a is not None:
        target_da = ndvi_a
    elif sar_db_a is not None:
        target_da = sar_db_a
    else:
        logger.error("No suitable target grid found")
        return

    # Reproject others to target
    if ndvi_a is not None and ndvi_a is not target_da:
        ndvi_a = reproject_match_safe(ndvi_a, target_da)
    if ndvi_b is not None and ndvi_b is not target_da:
        ndvi_b = reproject_match_safe(ndvi_b, target_da)
    if sar_db_a is not None and sar_db_a is not target_da:
        sar_db_a = reproject_match_safe(sar_db_a, target_da)
    if sar_db_b is not None and sar_db_b is not target_da:
        sar_db_b = reproject_match_safe(sar_db_b, target_da)

    results = compute_changes_and_fusion(
        ndvi_a, ndvi_b, sar_before_db=sar_db_a, sar_after_db=sar_db_b,
        ndvi_thresh=ndvi_thresh, sar_thresh_db=sar_thresh_db
    )

    out_prefix = outdir / "changes"
    out_prefix.mkdir(parents=True, exist_ok=True)

    if "delta_ndvi" in results:
        delta_ndvi = results["delta_ndvi"]
        save_cog(delta_ndvi, out_prefix / "delta_ndvi.tif")
        save_png(delta_ndvi, out_prefix / "delta_ndvi.png", cmap="RdYlGn", title="ΔNDVI")

    if "delta_sar_db" in results and results["delta_sar_db"] is not None:
        delta_sar_db = results["delta_sar_db"]
        save_cog(delta_sar_db, out_prefix / "delta_sar_db.tif")
        save_png(delta_sar_db, out_prefix / "delta_sar_db.png", cmap="bwr", title="ΔSAR dB")

    if "classification" in results and results["classification"] is not None:
        cls = xr.DataArray(results["classification"], coords=target_da.coords, dims=target_da.dims, name="change_class")
        save_cog(cls, out_prefix / "classification.tif")
        save_png(cls, out_prefix / "classification.png", cmap="tab20", title="Change Classification")

    logger.info("Pipeline finished successfully")

# -----------------------
# CLI
# -----------------------
if __name__ == "__main__":
    print("=== Change Detection Pipeline (S2 + S1 fusion) ===\n")

    # Customized inputs
    stac_url = "https://earth-search.aws.element84.com/v1"                                                              #input("Enter STAC API URL: ").strip()
    aoi_path =  r"D:\NHAI\Dec_2024\AutoProcessing\eo-sar-chande-detection\data\new_aoi.geojson"                         #input("Enter AOI GeoJSON/Shape path: ").strip()
    outdir =   r"D:\NHAI\Dec_2024\AutoProcessing\eo-sar-chande-detection\data\raw\ROI_1"                                 #input("Enter output directory path: ").strip()

    # Optional years with defaults
    try:
        year_a = int(input("Enter first year (default 2019): ") or 2019)
    except ValueError:
        year_a = 2019

    try:
        year_b = int(input("Enter second year (default 2024): ") or 2024)
    except ValueError:
        year_b = 2024

    print(f"\nRunning pipeline with parameters:\nSTAC: {stac_url}\nAOI: {aoi_path}\nOutput: {outdir}\nYears: {year_a} -> {year_b}\n")

    run_pipeline(
        stac_url=stac_url,
        aoi_path=aoi_path,
        outdir=outdir,
        year_a=year_a,
        year_b=year_b
    )
