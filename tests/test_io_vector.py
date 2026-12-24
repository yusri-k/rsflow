"""Unit tests for rsflow.io.vector (polygonize_raster)."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
from rasterio.crs import CRS
from rasterio.transform import from_origin

import rsflow as rf
from rsflow.io import RasterData, polygonize_raster, write_raster


def _make_class_raster(
    data: np.ndarray,
    *,
    origin_x: float = 400_000.0,
    origin_y: float = 9_200_000.0,
    res: float = 10.0,
    crs: CRS | None = None,
    nodata: int | float | None = -9999,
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


def _make_demo_scene() -> RasterData:
    """20x20 10m EPSG:32749 scene (1 px = 0.01 ha):
    - class 1: 10x10 block (100 px = 1.00 ha)
    - class 2: 5x5 block (25 px = 0.25 ha) + 2-px island (0.02 ha) -> 0.27 ha total
    - nodata (-9999): remaining pixels
    """
    nodata = -9999
    grid = np.full((20, 20), nodata, dtype=np.int32)
    grid[0:10, 0:10] = 1  # 100 px = 1.00 ha
    grid[12:17, 12:17] = 2  # 25 px = 0.25 ha
    grid[18, 2:4] = 2  # 2 px = 0.02 ha (isolated small island)
    return _make_class_raster(grid, res=10.0, nodata=nodata)


def test_polygonize_basic_rasterdata_and_path_areas_and_labels(tmp_path: Path) -> None:
    """Verify RasterData & Path parity, nodata exclusion, areas, and custom labels."""
    scene = _make_demo_scene()
    orig = scene.data.copy()

    tif_path = tmp_path / "classes.tif"
    write_raster(tif_path, scene.data, scene.profile, nodata=scene.nodata)

    gdf_mem = polygonize_raster(scene)
    gdf_disk = polygonize_raster(tif_path)

    # Caller RasterData never mutated
    np.testing.assert_array_equal(scene.data, orig)

    for gdf in (gdf_mem, gdf_disk):
        assert list(gdf.columns) == ["class_id", "area_ha", "geometry"]
        assert gdf.crs == CRS.from_epsg(32749)
        assert np.issubdtype(gdf["class_id"].dtype, np.integer)
        assert -9999 not in set(gdf["class_id"].tolist())
        assert len(gdf) == 3  # 1 patch of class 1 + 2 patches of class 2

        by_class = gdf.groupby("class_id")["area_ha"].sum()
        assert float(by_class[1]) == pytest.approx(1.00)
        assert float(by_class[2]) == pytest.approx(0.27)

    # Custom class_names, value_col, label_col
    gdf_named = polygonize_raster(
        scene,
        class_names={1: "forest", 2: "shrub"},
        value_col="lc_code",
        label_col="lc_label",
    )
    assert list(gdf_named.columns) == ["lc_code", "lc_label", "area_ha", "geometry"]
    assert set(gdf_named["lc_label"].tolist()) == {"forest", "shrub"}


def test_polygonize_classes_filter_min_area_before_dissolve() -> None:
    """Verify classes filter and min_area_ha dropping islands BEFORE dissolve."""
    scene = _make_demo_scene()

    # Only extract class 1
    only_1 = polygonize_raster(scene, classes=[1])
    assert set(only_1["class_id"].tolist()) == {1}
    assert float(only_1["area_ha"].sum()) == pytest.approx(1.00)

    # min_area_ha=0.1 drops 0.02 ha island BEFORE dissolve -> class 2 == 0.25 ha
    filtered = polygonize_raster(scene, min_area_ha=0.1, dissolve=True)
    assert len(filtered) == 2
    assert set(filtered["class_id"].tolist()) == {1, 2}
    areas = dict(zip(filtered["class_id"], filtered["area_ha"], strict=True))
    assert areas[1] == pytest.approx(1.00)
    assert areas[2] == pytest.approx(0.25)


def test_polygonize_connectivity_4_vs_8_and_simplify() -> None:
    """Verify diagonal pixels split under 4-connectivity, merge under 8-connectivity."""
    grid = np.full((8, 8), -9999, dtype=np.int16)
    grid[2, 2] = 1
    grid[3, 3] = 1  # Diagonally adjacent to (2, 2)
    raster = _make_class_raster(grid, res=10.0, nodata=-9999)

    g4 = polygonize_raster(raster, connectivity=4)
    g8 = polygonize_raster(raster, connectivity=8)
    assert len(g4) == 2
    assert len(g8) == 1
    assert float(g8["area_ha"].sum()) == pytest.approx(0.02)

    # Simplify preserves geometry validity and recomputes area_ha on final geometry
    stair = np.full((12, 12), -9999, dtype=np.int16)
    stair[2:10, 2:10] = 1
    stair[2:4, 8:10] = -9999  # notch to give simplify non-trivial vertices
    stair_raster = _make_class_raster(stair, res=10.0, nodata=-9999)

    simp = polygonize_raster(stair_raster, simplify_tolerance=5.0)
    assert len(simp) == 1
    assert bool(simp.geometry.is_valid.all())
    assert float(simp.loc[0, "area_ha"]) == pytest.approx(
        float(simp.geometry.area.iloc[0]) / 10_000.0
    )


def test_polygonize_multiband_and_int64_casting(tmp_path: Path) -> None:
    """Verify band=2 extraction (e.g. thematic_change) and int64 safe casting."""
    b1 = np.full((10, 10), 101, dtype=np.int32)
    b2 = np.zeros((10, 10), dtype=np.int32)
    b2[0:4, 0:5] = 1  # 20 px = 0.20 ha changed
    multi = _make_class_raster(
        np.stack([b1, b2], axis=0),
        res=10.0,
        nodata=-9999,
        descriptions=("transition_code", "changed"),
    )
    tif_path = tmp_path / "change.tif"
    write_raster(tif_path, multi.data, multi.profile, nodata=-9999)

    # Extract only changed==1 from band 2 on both RasterData and Path
    for inp in (multi, tif_path):
        gdf = polygonize_raster(inp, band=2, classes=[1])
        assert len(gdf) == 1
        assert int(gdf.loc[0, "class_id"]) == 1
        assert float(gdf.loc[0, "area_ha"]) == pytest.approx(0.20)

    # int64 values within int32 range succeed
    i64_ok = _make_class_raster(
        np.full((6, 6), 5, dtype=np.int64),
        res=10.0,
        nodata=-9999,
    )
    gdf_i64 = polygonize_raster(i64_ok)
    assert len(gdf_i64) == 1
    assert int(gdf_i64.loc[0, "class_id"]) == 5

    # int64 values exceeding int32 range raise ValueError
    i64_big = _make_class_raster(
        np.full((6, 6), 5_000_000_000, dtype=np.int64),
        res=10.0,
        nodata=-9999,
    )
    with pytest.raises(ValueError, match="exceed int32 range"):
        polygonize_raster(i64_big)


def test_polygonize_geographic_crs_empty_results_and_file_exports(
    tmp_path: Path,
) -> None:
    """Verify geographic CRS handling, empty results, GPKG/GeoJSON export & errors."""
    geo_raster = _make_class_raster(
        np.ones((6, 6), dtype=np.uint8),
        origin_x=113.0,
        origin_y=-1.0,
        res=0.001,
        crs=CRS.from_epsg(4326),
        nodata=0,
    )
    gdf_geo = polygonize_raster(geo_raster, include_area_ha=True)
    assert "area_ha" not in gdf_geo.columns
    assert list(gdf_geo.columns) == ["class_id", "geometry"]
    assert gdf_geo.crs == CRS.from_epsg(4326)

    with pytest.raises(ValueError, match="projected CRS"):
        polygonize_raster(geo_raster, min_area_ha=0.1)

    # Empty result (all nodata, unmatched classes, or min_area_ha filters everything)
    scene = _make_demo_scene()
    all_nodata = _make_class_raster(
        np.full((6, 6), -9999, dtype=np.int32),
        nodata=-9999,
    )
    empty_gpkg = tmp_path / "vec" / "empty.gpkg"
    for empty_gdf in (
        polygonize_raster(all_nodata, class_names={1: "forest"}, out_path=empty_gpkg),
        polygonize_raster(scene, classes=[99], class_names={1: "forest"}),
        polygonize_raster(scene, min_area_ha=10.0, class_names={1: "forest"}),
    ):
        assert len(empty_gdf) == 0
        assert list(empty_gdf.columns) == [
            "class_id",
            "class_name",
            "area_ha",
            "geometry",
        ]
        assert empty_gdf.crs == CRS.from_epsg(32749)
    assert empty_gpkg.exists()

    # Export to GeoPackage with explicit layer name & GeoJSON
    out_gpkg = tmp_path / "exports" / "land_cover.gpkg"
    out_geojson = tmp_path / "exports" / "land_cover.geojson"

    gdf_gpkg = polygonize_raster(
        scene,
        class_names={1: "forest", 2: "shrub"},
        dissolve=True,
        out_path=out_gpkg,
        layer="land_cover",
    )
    assert out_gpkg.exists()
    reloaded_gpkg = gpd.read_file(out_gpkg, layer="land_cover")
    assert len(reloaded_gpkg) == len(gdf_gpkg) == 2
    assert set(reloaded_gpkg["class_name"].tolist()) == {"forest", "shrub"}

    polygonize_raster(scene, out_path=out_geojson)
    assert out_geojson.exists()
    reloaded_json = gpd.read_file(out_geojson)
    assert len(reloaded_json) == 3

    with pytest.raises(FileExistsError):
        polygonize_raster(scene, out_path=out_gpkg, overwrite=False)


def test_polygonize_validation_errors(tmp_path: Path) -> None:
    """Verify clear ValueErrors on float rasters and invalid arguments."""
    scene = _make_demo_scene()
    flt = _make_class_raster(np.ones((6, 6), dtype=np.float32), nodata=-9999.0)

    with pytest.raises(ValueError, match="integer categorical raster dtype"):
        polygonize_raster(flt)
    with pytest.raises(ValueError, match="connectivity must be 4 or 8"):
        polygonize_raster(scene, connectivity=6)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="min_area_ha"):
        polygonize_raster(scene, min_area_ha=-1.0)
    with pytest.raises(ValueError, match="simplify_tolerance"):
        polygonize_raster(scene, simplify_tolerance=0.0)
    with pytest.raises(ValueError, match="at least one integer"):
        polygonize_raster(scene, classes=[])
    with pytest.raises(ValueError, match="out of bounds"):
        polygonize_raster(scene, band=2)
    with pytest.raises(ValueError, match="must differ from value_col"):
        polygonize_raster(
            scene,
            class_names={1: "forest"},
            value_col="cls",
            label_col="cls",
        )

    tif_path = tmp_path / "single.tif"
    write_raster(tif_path, scene.data, scene.profile, nodata=-9999)
    with pytest.raises(ValueError, match="out of bounds"):
        polygonize_raster(tif_path, band=3)


def test_io_vector_export() -> None:
    assert "polygonize_raster" in rf.io.__all__
