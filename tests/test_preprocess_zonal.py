"""Unit tests for rsflow.preprocess.zonal (zonal_stats)."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from rasterio.crs import CRS
from rasterio.transform import from_origin
from shapely.geometry import box

import rsflow as rf
from rsflow.io import RasterData, write_raster
from rsflow.preprocess import zonal_stats


def _make_raster(
    data: np.ndarray,
    *,
    origin_x: float = 400_000.0,
    origin_y: float = 9_200_000.0,
    res: float = 10.0,
    crs: CRS | None = None,
    nodata: int | float | None = -9999.0,
    descriptions: tuple[str | None, ...] = (),
) -> RasterData:
    arr = data[np.newaxis, :, :] if data.ndim == 2 else data
    resolved_crs = CRS.from_epsg(32749) if crs is None else crs
    transform = from_origin(origin_x, origin_y, res, res)
    profile = {
        "driver": "GTiff",
        "dtype": str(arr.dtype),
        "nodata": nodata,
        "width": int(arr.shape[2]),
        "height": int(arr.shape[1]),
        "count": int(arr.shape[0]),
        "crs": resolved_crs,
        "transform": transform,
    }
    return RasterData(
        data=arr,
        profile=profile,
        crs=resolved_crs,
        transform=transform,
        nodata=nodata,
        descriptions=descriptions,
    )


def test_zonal_stats_continuous_overlapping_path_vs_rasterdata_and_crs(
    tmp_path: Path,
) -> None:
    """Verify overlapping zones, prefix, out-of-bounds, Path==RasterData, and CRS."""
    nodata = -9999.0
    ox, oy, res = 400_000.0, 9_200_000.0, 10.0
    # 20x20 raster: left half (cols 0..9) = 10.0, right half (cols 10..19) = 30.0
    arr = np.full((1, 20, 20), 10.0, dtype=np.float32)
    arr[0, :, 10:] = 30.0
    # Inject 4 nodata pixels inside left half (rows 0..1, cols 0..1)
    arr[0, 0:2, 0:2] = nodata

    raster = _make_raster(arr, origin_x=ox, origin_y=oy, res=res, nodata=nodata)
    tif_path = tmp_path / "agb.tif"
    write_raster(tif_path, raster.data, raster.profile, nodata=nodata)

    # Polygons in EPSG:32749:
    # - left:    cols 0..9, rows 0..19 -> 200 px - 4 nodata = 196 px, all 10.0
    # - right:   cols 10..19, rows 0..19 -> 200 px, all 30.0
    # - overlap: cols 5..14, rows 0..19 -> 100 px of 10.0 + 100 px of 30.0 (mean=20.0)
    # - outside: completely outside raster extent -> count=0, mean=NaN
    zones = gpd.GeoDataFrame(
        {"zone_id": ["left", "right", "overlap", "outside"]},
        geometry=[
            box(ox, oy - 200.0, ox + 100.0, oy),
            box(ox + 100.0, oy - 200.0, ox + 200.0, oy),
            box(ox + 50.0, oy - 200.0, ox + 150.0, oy),
            box(ox + 500.0, oy - 200.0, ox + 600.0, oy),
        ],
        index=[10, 20, 30, 40],
        crs="EPSG:32749",
    )
    orig_cols = list(zones.columns)

    req_stats = ("count", "mean", "std", "min", "max", "sum", "median", "p10", "p90")
    res_mem = zonal_stats(raster, zones, stats=req_stats, prefix="agb_")
    res_disk = zonal_stats(tif_path, zones, stats=req_stats, prefix="agb_")

    # Caller GeoDataFrame not mutated; original index preserved
    assert list(zones.columns) == orig_cols
    assert list(res_mem.index) == [10, 20, 30, 40]

    # Left zone
    assert int(res_mem.loc[10, "agb_count"]) == 196
    assert res_mem.loc[10, "agb_mean"] == pytest.approx(10.0)
    assert res_mem.loc[10, "agb_std"] == pytest.approx(0.0)
    assert res_mem.loc[10, "agb_sum"] == pytest.approx(1960.0)

    # Right zone
    assert int(res_mem.loc[20, "agb_count"]) == 200
    assert res_mem.loc[20, "agb_mean"] == pytest.approx(30.0)
    assert res_mem.loc[20, "agb_min"] == pytest.approx(30.0)
    assert res_mem.loc[20, "agb_max"] == pytest.approx(30.0)

    # Overlapping zone (50% 10.0 and 50% 30.0)
    assert int(res_mem.loc[30, "agb_count"]) == 200
    assert res_mem.loc[30, "agb_mean"] == pytest.approx(20.0)
    assert res_mem.loc[30, "agb_std"] == pytest.approx(10.0)
    assert res_mem.loc[30, "agb_median"] == pytest.approx(20.0)
    assert res_mem.loc[30, "agb_p10"] == pytest.approx(10.0)
    assert res_mem.loc[30, "agb_p90"] == pytest.approx(30.0)

    # Outside zone
    assert int(res_mem.loc[40, "agb_count"]) == 0
    assert np.isnan(res_mem.loc[40, "agb_mean"])
    assert np.isnan(res_mem.loc[40, "agb_p90"])

    # Path input and RasterData input produce identical numeric outputs
    for s in req_stats:
        col = f"agb_{s}"
        np.testing.assert_allclose(
            res_disk[col].to_numpy(dtype=np.float64),
            res_mem[col].to_numpy(dtype=np.float64),
            equal_nan=True,
        )

    # Different vector CRS (EPSG:4326) auto-reprojects internally while keeping CRS
    zones_wgs84 = zones.to_crs("EPSG:4326")
    res_wgs84 = zonal_stats(tif_path, zones_wgs84, stats=("count", "mean"))
    assert res_wgs84.crs == CRS.from_epsg(4326)
    assert int(res_wgs84.loc[10, "count"]) == 196
    assert res_wgs84.loc[30, "mean"] == pytest.approx(20.0)


def test_zonal_stats_categorical_area_ha_and_geographic_crs(tmp_path: Path) -> None:
    """Verify categorical class counts, hectare areas, class_names, and EPSG:4326."""
    nodata = -9999
    ox, oy, res = 400_000.0, 9_200_000.0, 10.0  # 0.01 ha per pixel
    cls_arr = np.ones((1, 20, 20), dtype=np.int32)
    cls_arr[0, :10, 10:] = 2  # top-right 10x10 = class 2 (100 px)
    cls_arr[0, 10:, 10:] = 3  # bottom-right 10x10 = class 3 (100 px)
    cls_arr[0, 0:2, 0:2] = nodata  # 4 nodata in top-left

    raster = _make_raster(cls_arr, origin_x=ox, origin_y=oy, res=res, nodata=nodata)
    zones = gpd.GeoDataFrame(
        {"name": ["all_area", "right_half", "outside"]},
        geometry=[
            box(ox, oy - 200.0, ox + 200.0, oy),
            box(ox + 100.0, oy - 200.0, ox + 200.0, oy),
            box(ox + 500.0, oy - 200.0, ox + 600.0, oy),
        ],
        crs="EPSG:32749",
    )

    # Without class_names
    res_raw = zonal_stats(raster, zones, categorical=True)
    assert int(res_raw.loc[0, "count"]) == 396
    assert int(res_raw.loc[0, "majority"]) == 1
    assert int(res_raw.loc[0, "class_1_count"]) == 196
    assert res_raw.loc[0, "class_1_ha"] == pytest.approx(1.96)
    assert int(res_raw.loc[0, "class_2_count"]) == 100
    assert res_raw.loc[0, "class_2_ha"] == pytest.approx(1.00)
    assert int(res_raw.loc[1, "class_1_count"]) == 0
    assert res_raw.loc[1, "class_1_ha"] == pytest.approx(0.0)
    assert int(res_raw.loc[2, "count"]) == 0
    assert pd.isna(res_raw.loc[2, "majority"])

    # With class_names & saving to GeoPackage
    names = {1: "forest", 2: "shrub", 3: "open"}
    out_gpkg = tmp_path / "zonal" / "lc_summary.gpkg"
    res_named = zonal_stats(
        raster,
        zones,
        categorical=True,
        class_names=names,
        prefix="lc_",
        out_path=out_gpkg,
    )
    assert out_gpkg.exists()
    assert int(res_named.loc[0, "lc_class_forest_count"]) == 196
    assert res_named.loc[0, "lc_class_forest_ha"] == pytest.approx(1.96)
    assert res_named.loc[0, "lc_class_shrub_ha"] == pytest.approx(1.00)
    assert res_named.loc[0, "lc_class_open_ha"] == pytest.approx(1.00)

    reloaded = gpd.read_file(out_gpkg)
    assert len(reloaded) == 3
    assert int(reloaded.loc[0, "lc_class_forest_count"]) == 196

    with pytest.raises(FileExistsError):
        zonal_stats(raster, zones, categorical=True, out_path=out_gpkg, overwrite=False)

    # Geographic CRS (EPSG:4326) must NOT create *_ha columns
    geo_raster = _make_raster(
        np.ones((1, 10, 10), dtype=np.int16),
        origin_x=113.0,
        origin_y=-1.0,
        res=0.001,
        crs=CRS.from_epsg(4326),
        nodata=-9999,
    )
    geo_zones = gpd.GeoDataFrame(
        {"id": [1]},
        geometry=[box(113.0, -1.01, 113.01, -1.0)],
        crs="EPSG:4326",
    )
    geo_res = zonal_stats(geo_raster, geo_zones, categorical=True)
    assert "class_1_count" in geo_res.columns
    assert not any(c.endswith("_ha") for c in geo_res.columns)


def test_zonal_stats_multiband_empty_zones_and_errors() -> None:
    """Verify band=2 selection, empty GeoDataFrame handling, and validation errors."""
    ox, oy, res = 400_000.0, 9_200_000.0, 10.0
    data = np.stack(
        [
            np.full((10, 10), 5.0, dtype=np.float32),
            np.full((10, 10), 42.0, dtype=np.float32),
        ],
        axis=0,
    )
    raster = _make_raster(data, origin_x=ox, origin_y=oy, res=res)
    zones = gpd.GeoDataFrame(
        {"id": [1]},
        geometry=[box(ox, oy - 100.0, ox + 100.0, oy)],
        crs="EPSG:32749",
    )

    res_b2 = zonal_stats(raster, zones, band=2, stats=("count", "mean", "majority"))
    assert int(res_b2.loc[0, "count"]) == 100
    assert res_b2.loc[0, "mean"] == pytest.approx(42.0)
    assert res_b2.loc[0, "majority"] == pytest.approx(42.0)

    # Empty GeoDataFrame returns valid empty GeoDataFrame with expected columns
    empty_zones = zones.iloc[0:0].copy()
    empty_res = zonal_stats(raster, empty_zones, stats=("count", "mean"))
    assert len(empty_res) == 0
    assert {"count", "mean"}.issubset(set(empty_res.columns))

    # Validation errors
    with pytest.raises(ValueError, match="Unknown statistic"):
        zonal_stats(raster, zones, stats=("mean", "skewness"))
    with pytest.raises(ValueError, match="at least one statistic"):
        zonal_stats(raster, zones, stats=[])
    with pytest.raises(ValueError, match=r"in \[0, 100\]"):
        zonal_stats(raster, zones, stats=("p120",))
    with pytest.raises(ValueError, match="integer raster dtype"):
        zonal_stats(raster, zones, categorical=True)
    with pytest.raises(ValueError, match="out of bounds"):
        zonal_stats(raster, zones, band=3)


def test_preprocess_zonal_export() -> None:
    assert "zonal_stats" in rf.preprocess.__all__
