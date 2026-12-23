"""Unit tests for rsflow.preprocess.spatial (clip_raster and mosaic_rasters)."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
from rasterio.crs import CRS
from rasterio.transform import from_bounds, from_origin
from rasterio.warp import transform_bounds
from shapely.geometry import box

import rsflow as rf
from rsflow.io import RasterData, is_cog, read_raster, write_raster
from rsflow.preprocess import clip_raster, mosaic_rasters


def _make_tile(
    data: np.ndarray,
    *,
    origin_x: float = 400_000.0,
    origin_y: float = 9_200_000.0,
    res: float = 10.0,
    crs: CRS | None = None,
    nodata: int | float | None = -9999.0,
    descriptions: tuple[str | None, ...] = (),
) -> RasterData:
    resolved_crs = CRS.from_epsg(32749) if crs is None else crs
    transform = from_origin(origin_x, origin_y, res, res)
    profile = {
        "driver": "GTiff",
        "dtype": str(data.dtype),
        "nodata": nodata,
        "width": int(data.shape[2]),
        "height": int(data.shape[1]),
        "count": int(data.shape[0]),
        "crs": resolved_crs,
        "transform": transform,
    }
    return RasterData(
        data=data,
        profile=profile,
        crs=resolved_crs,
        transform=transform,
        nodata=nodata,
        descriptions=descriptions,
    )


def test_clip_raster_crop_nocrop_invert_and_geometry_types(
    tmp_path: Path,
    synthetic_tif_path: Path,
    synthetic_raster_data: RasterData,
) -> None:
    """Test clip_raster with GeoDataFrame, .gpkg, shapely box, crop, and invert."""
    x0, y0 = 400_000.0, 9_200_000.0
    # 10x10 pixel interior box covering rows [8:18], cols [10:20]
    aoi = box(x0 + 100.0, y0 - 180.0, x0 + 200.0, y0 - 80.0)
    gdf_utm = gpd.GeoDataFrame({"id": [1]}, geometry=[aoi], crs=CRS.from_epsg(32749))
    gdf_wgs84 = gdf_utm.to_crs(CRS.from_epsg(4326))
    gpkg_path = tmp_path / "aoi.gpkg"
    gdf_wgs84.to_file(gpkg_path, driver="GPKG")

    orig_copy = synthetic_raster_data.data.copy()

    # 1. Cropped clip from Path with EPSG:4326 .gpkg -> shrinks & shifts transform
    clipped_path = clip_raster(synthetic_tif_path, gpkg_path, crop=True)
    assert clipped_path.height <= 12 and clipped_path.width <= 12
    assert clipped_path.transform != synthetic_raster_data.transform
    assert clipped_path.descriptions == ("B4", "B8", "B11")

    # 2. Cropped clip from RasterData with shapely box -> exact 10x10 window
    clipped_mem = clip_raster(synthetic_raster_data, aoi, crop=True)
    np.testing.assert_array_equal(synthetic_raster_data.data, orig_copy)
    assert clipped_mem.shape == (3, 10, 10)
    assert clipped_mem.transform == from_origin(x0 + 100.0, y0 - 80.0, 10.0, 10.0)
    np.testing.assert_array_equal(
        clipped_mem.data,
        synthetic_raster_data.data[:, 8:18, 10:20],
    )

    # 3. crop=False keeps original dimensions and masks outside pixels to nodata
    masked_only = clip_raster(synthetic_raster_data, gdf_utm, crop=False)
    assert masked_only.shape == synthetic_raster_data.shape
    assert masked_only.transform == synthetic_raster_data.transform
    assert np.all(masked_only.data[:, 0, 0] == -9999.0)
    assert np.all(masked_only.data[:, 30, 30] == -9999.0)
    np.testing.assert_array_equal(
        masked_only.data[:, 8:18, 10:20],
        synthetic_raster_data.data[:, 8:18, 10:20],
    )

    # 4. invert=True masks interior of AOI to nodata and preserves exterior
    inverted = clip_raster(synthetic_raster_data, aoi, invert=True)
    assert inverted.shape == synthetic_raster_data.shape
    assert np.all(inverted.data[:, 8:18, 10:20] == -9999.0)
    np.testing.assert_array_equal(
        inverted.data[:, 25:30, 25:30],
        synthetic_raster_data.data[:, 25:30, 25:30],
    )


def test_clip_raster_integer_nodata_promotion_cog_and_errors(
    tmp_path: Path,
    synthetic_tif_path: Path,
) -> None:
    """Verify safe int->float32+NaN promotion, COG output, overwrite, no-overlap."""
    int_arr = np.zeros((1, 16, 16), dtype=np.uint16)
    int_arr[0, 4:12, 4:12] = 500
    int_raster = _make_tile(int_arr, nodata=None, descriptions=("DN",))

    aoi = box(400_020.0, 9_199_860.0, 400_140.0, 9_199_980.0)
    clipped = clip_raster(int_raster, aoi, crop=False)
    assert clipped.data.dtype == np.float32
    assert np.isnan(clipped.nodata)  # type: ignore[arg-type]
    # Outside AOI is NaN, while valid interior 0 pixels remain 0.0 (not masked)
    assert np.isnan(clipped.data[0, 0, 0])
    assert clipped.data[0, 2, 2] == pytest.approx(0.0)
    assert clipped.data[0, 6, 6] == pytest.approx(500.0)

    # COG export + overwrite=False
    cog_out = tmp_path / "clipped" / "clip_cog.tif"
    clip_raster(synthetic_tif_path, aoi, crop=True, out_path=cog_out, cog=True)
    assert is_cog(cog_out) is True
    with pytest.raises(FileExistsError):
        clip_raster(synthetic_tif_path, aoi, out_path=cog_out, overwrite=False)

    # Disjoint polygon -> clear ValueError
    far_box = box(500_000.0, 9_000_000.0, 501_000.0, 9_001_000.0)
    with pytest.raises(ValueError, match="does not overlap"):
        clip_raster(synthetic_tif_path, far_box)


@pytest.mark.parametrize(
    ("method", "expected_overlap"),
    [
        ("first", 10.0),
        ("last", 30.0),
        ("min", 10.0),
        ("max", 30.0),
        ("mean", 20.0),
    ],
)
def test_mosaic_rasters_overlap_methods(
    method: str,
    expected_overlap: float,
) -> None:
    """Verify first/last/min/max/mean blending on overlapping tiles and corners."""
    nodata = -9999.0
    # Tile 1: top-left 16x16 at (400_000, 9_200_000)
    t1_arr = np.full((2, 16, 16), 10.0, dtype=np.float32)
    t1_arr[:, 0, 0] = nodata
    t1 = _make_tile(
        t1_arr,
        origin_x=400_000.0,
        origin_y=9_200_000.0,
        res=10.0,
        nodata=nodata,
        descriptions=("B4", "B8"),
    )

    # Tile 2: shifted 8 px right & down -> 8x8 overlap + empty corners
    t2_arr = np.full((2, 16, 16), 30.0, dtype=np.float32)
    t2 = _make_tile(
        t2_arr,
        origin_x=400_080.0,
        origin_y=9_199_920.0,
        res=10.0,
        nodata=nodata,
        descriptions=("B4", "B8"),
    )

    mosaic = mosaic_rasters([t1, t2], method=method)  # type: ignore[arg-type]

    assert mosaic.shape == (2, 24, 24)
    assert mosaic.descriptions == ("B4", "B8")
    assert mosaic.transform == from_origin(400_000.0, 9_200_000.0, 10.0, 10.0)

    # Tile-1-only area (top-left) -> 10.0 (except nodata at 0,0)
    assert np.all(mosaic.data[:, 0, 0] == nodata)
    np.testing.assert_allclose(mosaic.data[:, 2:6, 2:6], 10.0, atol=1e-5)
    # Overlap region [8:16, 8:16] -> expected_overlap
    np.testing.assert_allclose(mosaic.data[:, 9:15, 9:15], expected_overlap, atol=1e-5)
    # Tile-2-only area (bottom-right) -> 30.0
    np.testing.assert_allclose(mosaic.data[:, 18:22, 18:22], 30.0, atol=1e-5)
    # Uncovered corners (top-right [0:8, 16:24] & bottom-left [16:24, 0:8]) -> nodata
    assert np.all(mosaic.data[:, 1:7, 17:23] == nodata)
    assert np.all(mosaic.data[:, 17:23, 1:7] == nodata)


def test_mosaic_rasters_cross_crs_hist_match_and_cog(tmp_path: Path) -> None:
    """Test cross-CRS mosaicking, match_hist=True harmonization, and COG export."""
    rng = np.random.default_rng(91)
    nodata = -9999.0

    # Tile 1 in EPSG:32749 with mean ~0.25
    t1_arr = rng.normal(0.25, 0.03, size=(2, 20, 20)).astype(np.float32)
    t1 = _make_tile(
        t1_arr,
        origin_x=400_000.0,
        origin_y=9_200_000.0,
        res=10.0,
        nodata=nodata,
        descriptions=("B4", "B8"),
    )

    # Tile 2 adjacent to the right in EPSG:4326 with shifted mean ~0.75
    wgs84 = CRS.from_epsg(4326)
    lon_min, lat_min, lon_max, lat_max = transform_bounds(
        CRS.from_epsg(32749),
        wgs84,
        400_180.0,
        9_199_800.0,
        400_380.0,
        9_200_000.0,
    )
    t2_arr = rng.normal(0.75, 0.06, size=(2, 20, 20)).astype(np.float32)
    t2_transform = from_bounds(lon_min, lat_min, lon_max, lat_max, 20, 20)
    t2 = RasterData(
        data=t2_arr,
        profile={
            "driver": "GTiff",
            "dtype": "float32",
            "nodata": nodata,
            "width": 20,
            "height": 20,
            "count": 2,
            "crs": wgs84,
            "transform": t2_transform,
        },
        crs=wgs84,
        transform=t2_transform,
        nodata=nodata,
        descriptions=("B4", "B8"),
    )

    t1_path = write_raster(
        tmp_path / "t1.tif", t1.data, t1.profile, descriptions=t1.descriptions
    )
    t2_path = write_raster(
        tmp_path / "t2.tif", t2.data, t2.profile, descriptions=t2.descriptions
    )
    cog_out = tmp_path / "mosaic" / "seamless_cog.tif"

    mosaic = mosaic_rasters(
        [t1_path, t2_path],
        method="first",
        match_hist=True,
        out_path=cog_out,
        cog=True,
    )

    assert mosaic.crs == CRS.from_epsg(32749)
    assert mosaic.width >= 36
    assert is_cog(cog_out) is True

    # Right half (originally ~0.75) should now match tile 1's ~0.25 distribution
    right_vals = mosaic.data[0, 4:16, 24:34]
    valid_right = right_vals[right_vals != nodata]
    assert valid_right.size > 0
    assert abs(float(np.mean(valid_right)) - 0.25) < 0.05

    reloaded = read_raster(cog_out)
    assert reloaded.descriptions == ("B4", "B8")

    with pytest.raises(FileExistsError):
        mosaic_rasters([t1_path, t2_path], out_path=cog_out, overwrite=False)


def test_mosaic_rasters_validation_errors() -> None:
    """Verify clear ValueError messages for invalid mosaic inputs."""
    t2b = _make_tile(np.ones((2, 8, 8), dtype=np.float32))
    t3b = _make_tile(np.ones((3, 8, 8), dtype=np.float32))

    with pytest.raises(ValueError, match="at least one raster"):
        mosaic_rasters([])

    with pytest.raises(ValueError, match="same band count"):
        mosaic_rasters([t2b, t3b])

    with pytest.raises(ValueError, match="Unknown mosaic method"):
        mosaic_rasters([t2b, t2b], method="median")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="reference_index"):
        mosaic_rasters([t2b, t2b], reference_index=5)


def test_preprocess_spatial_exports() -> None:
    assert {"clip_raster", "mosaic_rasters"}.issubset(set(rf.preprocess.__all__))
