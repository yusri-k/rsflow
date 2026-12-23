"""Unit tests for rsflow.preprocess.composite (stack_rasters, temporal_composite)."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest
from rasterio.crs import CRS
from rasterio.transform import from_origin

import rsflow as rf
from rsflow.io import RasterData, is_cog, read_raster, write_raster
from rsflow.preprocess import stack_rasters, temporal_composite


def _make_raster(
    data: np.ndarray,
    *,
    origin_x: float = 400_000.0,
    origin_y: float = 9_200_000.0,
    res: float = 10.0,
    nodata: int | float | None = -9999.0,
    descriptions: tuple[str | None, ...] = (),
) -> RasterData:
    arr = data[np.newaxis, :, :] if data.ndim == 2 else data
    crs = CRS.from_epsg(32749)
    transform = from_origin(origin_x, origin_y, res, res)
    profile = {
        "driver": "GTiff",
        "dtype": str(arr.dtype),
        "nodata": nodata,
        "width": int(arr.shape[2]),
        "height": int(arr.shape[1]),
        "count": int(arr.shape[0]),
        "crs": crs,
        "transform": transform,
    }
    return RasterData(
        data=arr,
        profile=profile,
        crs=crs,
        transform=transform,
        nodata=nodata,
        descriptions=descriptions,
    )


def test_stack_rasters_same_grid_descriptions_and_mixed_dtypes(tmp_path: Path) -> None:
    """Stack optical (uint16) + DEM (float32) + index (float32) on identical grid."""
    opt_arr = np.stack(
        [
            np.full((12, 12), 1000, dtype=np.uint16),
            np.full((12, 12), 2500, dtype=np.uint16),
        ],
        axis=0,
    )
    opt_arr[:, 0, 0] = 0
    opt = _make_raster(opt_arr, nodata=0, descriptions=("B4", "B8"))

    dem_arr = np.full((1, 12, 12), 120.5, dtype=np.float32)
    dem_arr[0, 1, 1] = -9999.0
    dem = _make_raster(dem_arr, nodata=-9999.0, descriptions=("DEM",))

    idx_arr = np.full((1, 12, 12), 0.65, dtype=np.float32)
    idx_path = tmp_path / "ndvi_layer.tif"
    write_raster(
        idx_path,
        idx_arr,
        _make_raster(idx_arr, nodata=-9999.0).profile,
        nodata=-9999.0,
    )

    opt_orig = opt.data.copy()
    dem_orig = dem.data.copy()

    out_cog = tmp_path / "stack" / "features_cog.tif"
    stacked = stack_rasters(
        [opt, dem, idx_path],
        nodata=-9999.0,
        out_path=out_cog,
        cog=True,
    )

    # Inputs never mutated
    np.testing.assert_array_equal(opt.data, opt_orig)
    np.testing.assert_array_equal(dem.data, dem_orig)

    assert stacked.shape == (4, 12, 12)
    assert stacked.data.dtype == np.float32
    assert stacked.nodata == -9999.0
    assert stacked.descriptions == ("B4", "B8", "DEM", "ndvi_layer_b1")

    # Original nodata values harmonized to -9999.0
    assert np.all(stacked.data[:2, 0, 0] == -9999.0)
    assert stacked.data[2, 1, 1] == pytest.approx(-9999.0)
    # Valid values preserved accurately
    assert stacked.data[0, 5, 5] == pytest.approx(1000.0)
    assert stacked.data[1, 5, 5] == pytest.approx(2500.0)
    assert stacked.data[2, 5, 5] == pytest.approx(120.5)
    assert stacked.data[3, 5, 5] == pytest.approx(0.65)

    # COG output & overwrite=False
    assert out_cog.exists()
    assert is_cog(out_cog)
    reloaded = read_raster(out_cog)
    np.testing.assert_allclose(reloaded.data, stacked.data, atol=1e-5)

    with pytest.raises(FileExistsError):
        stack_rasters([opt, dem], out_path=out_cog, overwrite=False)


def test_stack_rasters_auto_align_custom_names_and_errors() -> None:
    """Verify align=True with per-raster resampling, custom band_names, and errors."""
    r_fine = _make_raster(
        np.full((1, 16, 16), 0.4, dtype=np.float32),
        res=10.0,
        descriptions=("B8",),
    )
    cls_coarse = _make_raster(
        np.full((1, 8, 8), 3, dtype=np.int16),
        res=20.0,
        nodata=-9999,
        descriptions=("LC",),
    )

    with pytest.raises(ValueError, match="align=True"):
        stack_rasters([r_fine, cls_coarse], align=False)

    stacked = stack_rasters(
        [r_fine, cls_coarse],
        align=True,
        reference_index=0,
        resampling=["bilinear", "nearest"],
        band_names=["nir", "landcover"],
    )
    assert stacked.shape == (2, 16, 16)
    assert stacked.transform == r_fine.transform
    assert stacked.descriptions == ("nir", "landcover")
    np.testing.assert_allclose(stacked.data[0], 0.4, atol=1e-5)
    np.testing.assert_allclose(stacked.data[1], 3.0, atol=1e-5)

    # Mismatched band_names length
    with pytest.raises(ValueError, match="band_names length"):
        stack_rasters([r_fine, r_fine], band_names=["only_one"])

    # Empty input sequence
    with pytest.raises(ValueError, match="at least one raster"):
        stack_rasters([])


def test_temporal_composite_cloud_free_and_all_methods(tmp_path: Path) -> None:
    """Verify cloud-free compositing across 4 dates with all statistical methods."""
    nodata = -9999.0
    # 4 dates, 2 bands, 8x8 grid
    # Known values on clear pixels: band 0 -> [10, 20, 30, 50], band 1 -> [2, 4, 6, 8]
    vals_b0 = [10.0, 20.0, 30.0, 50.0]
    vals_b1 = [2.0, 4.0, 6.0, 8.0]

    dates: list[RasterData] = []
    for i in range(4):
        arr = np.empty((2, 8, 8), dtype=np.float32)
        arr[0] = vals_b0[i]
        arr[1] = vals_b1[i]
        # Distinct partial cloud patch per date (row i, cols 0..3)
        arr[:, i, 0:4] = nodata
        # Persistent cloud across ALL dates at corner (6:8, 6:8)
        arr[:, 6:8, 6:8] = nodata
        dates.append(_make_raster(arr, nodata=nodata, descriptions=("B4", "B8")))

    orig_first = dates[0].data.copy()

    # Verify NO RuntimeWarning ("All-NaN slice encountered") is emitted
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        med = temporal_composite(dates, method="median")

    all_nan_warnings = [w for w in caught if "All-NaN" in str(w.message)]
    assert not all_nan_warnings

    # Input not mutated
    np.testing.assert_array_equal(dates[0].data, orig_first)
    assert med.shape == (2, 8, 8)
    assert med.data.dtype == np.float32
    assert med.descriptions == ("B4", "B8")

    # Clear everywhere pixel (5, 5): median([10, 20, 30, 50]) = 25.0
    assert med.data[0, 5, 5] == pytest.approx(25.0)
    assert med.data[1, 5, 5] == pytest.approx(5.0)
    # Row 0 cloudy on date 0 -> valid dates [20, 30, 50] -> median = 30.0
    assert med.data[0, 0, 1] == pytest.approx(30.0)
    # Row 3 cloudy on date 3 -> valid dates [10, 20, 30] -> median = 20.0
    assert med.data[0, 3, 1] == pytest.approx(20.0)
    # Persistent all-cloudy corner remains nodata
    assert np.all(med.data[:, 6:8, 6:8] == nodata)

    # Check mean, min, max, std, percentile(75), percentile(25) analytically
    mean_res = temporal_composite(dates, method="mean")
    min_res = temporal_composite(dates, method="min")
    max_res = temporal_composite(dates, method="max")
    std_res = temporal_composite(dates, method="std")
    p75_res = temporal_composite(dates, method="percentile", percentile=75.0)
    p25_res = temporal_composite(dates, method="percentile", percentile=25.0)

    sample = np.array(vals_b0, dtype=np.float64)
    assert mean_res.data[0, 5, 5] == pytest.approx(float(np.mean(sample)))
    assert min_res.data[0, 5, 5] == pytest.approx(10.0)
    assert max_res.data[0, 5, 5] == pytest.approx(50.0)
    assert std_res.data[0, 5, 5] == pytest.approx(float(np.std(sample)), rel=1e-5)
    assert p75_res.data[0, 5, 5] == pytest.approx(float(np.percentile(sample, 75.0)))
    assert p25_res.data[0, 5, 5] == pytest.approx(float(np.percentile(sample, 25.0)))

    # COG export & overwrite=False
    out_cog = tmp_path / "comp" / "median_cog.tif"
    comp_cog = temporal_composite(dates, method="median", out_path=out_cog, cog=True)
    assert out_cog.exists()
    assert is_cog(out_cog)
    np.testing.assert_allclose(read_raster(out_cog).data, comp_cog.data, atol=1e-5)

    with pytest.raises(FileExistsError):
        temporal_composite(dates, out_path=out_cog, overwrite=False)


def test_temporal_composite_align_and_validation_errors() -> None:
    """Verify align=True/False behavior and parameter validation errors."""
    d1 = _make_raster(np.full((2, 12, 12), 10.0, dtype=np.float32), res=10.0)
    d2_coarse = _make_raster(np.full((2, 6, 6), 20.0, dtype=np.float32), res=20.0)

    with pytest.raises(ValueError, match="align=True"):
        temporal_composite([d1, d2_coarse], align=False)

    aligned_comp = temporal_composite([d1, d2_coarse], method="mean", align=True)
    assert aligned_comp.shape == (2, 12, 12)
    assert aligned_comp.transform == d1.transform
    np.testing.assert_allclose(aligned_comp.data, 15.0, atol=1e-4)

    # Validation errors
    with pytest.raises(ValueError, match="at least one raster"):
        temporal_composite([])

    d_1band = _make_raster(np.full((1, 12, 12), 5.0, dtype=np.float32), res=10.0)
    with pytest.raises(ValueError, match="same band count"):
        temporal_composite([d1, d_1band])

    with pytest.raises(ValueError, match="Unknown composite method"):
        temporal_composite([d1], method="mode")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="percentile"):
        temporal_composite([d1], method="percentile", percentile=105.0)
    with pytest.raises(ValueError, match="percentile"):
        temporal_composite([d1], method="percentile", percentile=-1.0)


def test_preprocess_composite_exports() -> None:
    assert {"stack_rasters", "temporal_composite"}.issubset(set(rf.preprocess.__all__))
