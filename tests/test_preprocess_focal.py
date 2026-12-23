"""Unit tests for rsflow.preprocess.focal (focal_stats)."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest
from rasterio.crs import CRS
from rasterio.transform import from_origin

import rsflow as rf
from rsflow.io import RasterData, is_cog, read_raster
from rsflow.preprocess import focal_stats


def _make_raster(
    data: np.ndarray,
    *,
    nodata: int | float | None = -9999.0,
    descriptions: tuple[str | None, ...] = (),
) -> RasterData:
    arr = data[np.newaxis, :, :] if data.ndim == 2 else data
    crs = CRS.from_epsg(32749)
    transform = from_origin(400_000.0, 9_200_000.0, 10.0, 10.0)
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


def test_focal_stats_exact_all_eight_statistics_center_and_border() -> None:
    """Verify exact values for all 8 stats at both interior and border pixels."""
    rng = np.random.default_rng(42)
    grid = rng.uniform(1.0, 50.0, size=(9, 9)).astype(np.float32)
    raster = _make_raster(grid, nodata=-9999.0, descriptions=("B8",))

    all_stats = ("mean", "std", "var", "min", "max", "range", "sum", "median")
    res = focal_stats(raster, stats=all_stats, size=3, shape="square")

    assert res.shape == (8, 9, 9)
    assert res.data.dtype == np.float32
    assert res.descriptions == tuple(f"B8_{s}_3x3" for s in all_stats)

    # Check interior pixel (4, 4) -> full 3x3 window [3:6, 3:6]
    win_center = grid[3:6, 3:6].astype(np.float64)
    # Check corner border pixel (0, 0) -> partial 2x2 window [0:2, 0:2]
    win_corner = grid[0:2, 0:2].astype(np.float64)

    for (r, c), win in [((4, 4), win_center), ((0, 0), win_corner)]:
        expected = {
            "mean": float(np.mean(win)),
            "std": float(np.std(win)),
            "var": float(np.var(win)),
            "min": float(np.min(win)),
            "max": float(np.max(win)),
            "range": float(np.max(win) - np.min(win)),
            "sum": float(np.sum(win)),
            "median": float(np.median(win)),
        }
        for idx, stat_name in enumerate(all_stats):
            assert res.data[idx, r, c] == pytest.approx(
                expected[stat_name], rel=1e-4, abs=1e-4
            )


def test_focal_stats_numerical_stability_large_offset_values() -> None:
    """Verify shifted variance/std remains accurate on large DEM-like values."""
    # Large elevation around 3000.0 with small +/- 0.5 checkerboard variation
    yy, xx = np.indices((12, 12))
    dem_grid = (3000.0 + np.where((yy + xx) % 2 == 0, 0.5, -0.5)).astype(np.float32)
    raster = _make_raster(dem_grid, nodata=-9999.0, descriptions=("DEM",))

    res = focal_stats(raster, stats=("var", "std"), size=3)
    win = dem_grid[4:7, 4:7].astype(np.float64)
    assert res.data[0, 5, 5] == pytest.approx(float(np.var(win)), rel=1e-5, abs=1e-5)
    assert res.data[1, 5, 5] == pytest.approx(float(np.std(win)), rel=1e-5, abs=1e-5)


def test_focal_stats_anti_nan_bleeding_preserve_nodata_and_min_valid() -> None:
    """Verify no NaN bleeding, preserve_nodata True/False, and min_valid filtering."""
    nodata = -9999.0
    grid = np.full((9, 9), 10.0, dtype=np.float32)
    grid[4, 4] = nodata  # Single cloudy pixel in center
    raster = _make_raster(grid, nodata=nodata)

    # 1. preserve_nodata=True: center stays nodata, immediate neighbors stay 10.0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res_pres = focal_stats(
            raster, stats=("mean", "median"), size=3, preserve_nodata=True
        )
    assert not [w for w in caught if "All-NaN" in str(w.message)]

    assert res_pres.data[0, 4, 4] == pytest.approx(nodata)
    assert res_pres.data[1, 4, 4] == pytest.approx(nodata)
    assert res_pres.data[0, 4, 5] == pytest.approx(10.0)
    assert res_pres.data[1, 4, 5] == pytest.approx(10.0)
    assert res_pres.data[0, 3, 3] == pytest.approx(10.0)

    # 2. preserve_nodata=False: center hole gets gap-filled to 10.0 from neighbors
    res_fill = focal_stats(
        raster, stats=("mean", "median"), size=3, preserve_nodata=False
    )
    assert res_fill.data[0, 4, 4] == pytest.approx(10.0)
    assert res_fill.data[1, 4, 4] == pytest.approx(10.0)

    # 3. min_valid=9 on 3x3 square: corners (4 valid), edges (6 valid), and
    #    neighbors of center nodata (8 valid) all become nodata; far interior stays 10
    res_minv = focal_stats(raster, stats="mean", size=3, min_valid=9)
    assert res_minv.data[0, 0, 0] == pytest.approx(nodata)
    assert res_minv.data[0, 0, 4] == pytest.approx(nodata)
    assert res_minv.data[0, 4, 5] == pytest.approx(nodata)
    assert res_minv.data[0, 2, 2] == pytest.approx(10.0)


def test_focal_stats_circle_vs_square_footprint() -> None:
    """Verify 5x5 circle excludes the 4 corner cells included by 5x5 square."""
    grid = np.zeros((7, 7), dtype=np.float32)
    # Place spike at (1, 1), which is a corner of the 5x5 window centered at (3, 3)
    grid[1, 1] = 100.0
    raster = _make_raster(grid, nodata=-9999.0)

    sq = focal_stats(raster, stats=("max", "sum"), size=5, shape="square")
    ci = focal_stats(raster, stats=("max", "sum"), size=5, shape="circle")

    # Square window centered at (3, 3) covers [1..5, 1..5] -> sees (1, 1) = 100
    assert sq.data[0, 3, 3] == pytest.approx(100.0)
    assert sq.data[1, 3, 3] == pytest.approx(100.0)
    # Circle (r=2) has dist^2 = (-2)^2 + (-2)^2 = 8 > 4 -> excludes (1, 1)
    assert ci.data[0, 3, 3] == pytest.approx(0.0)
    assert ci.data[1, 3, 3] == pytest.approx(0.0)


def test_focal_stats_band_subset_append_cog_and_errors(tmp_path: Path) -> None:
    """Verify bands subset, append=True, COG export, immutability, and errors."""
    arr = np.stack(
        [
            np.full((10, 10), 0.2, dtype=np.float32),
            np.full((10, 10), 0.7, dtype=np.float32),
        ],
        axis=0,
    )
    raster = _make_raster(arr, nodata=-9999.0, descriptions=("B4", "B8"))
    orig = raster.data.copy()

    out_cog = tmp_path / "focal" / "texture_cog.tif"
    res = focal_stats(
        raster,
        stats=("mean", "std"),
        size=3,
        bands=["B8"],
        append=True,
        out_path=out_cog,
        cog=True,
    )

    np.testing.assert_array_equal(raster.data, orig)
    assert res.shape == (4, 10, 10)
    assert res.descriptions == ("B4", "B8", "B8_mean_3x3", "B8_std_3x3")
    np.testing.assert_allclose(res.data[0], 0.2, atol=1e-5)
    np.testing.assert_allclose(res.data[1], 0.7, atol=1e-5)
    np.testing.assert_allclose(res.data[2], 0.7, atol=1e-5)
    np.testing.assert_allclose(res.data[3], 0.0, atol=1e-5)

    assert out_cog.exists()
    assert is_cog(out_cog)
    np.testing.assert_allclose(read_raster(out_cog).data, res.data, atol=1e-5)

    with pytest.raises(FileExistsError):
        focal_stats(raster, out_path=out_cog, overwrite=False)

    # Validation errors
    with pytest.raises(ValueError, match="odd integer >= 3"):
        focal_stats(raster, size=4)
    with pytest.raises(ValueError, match="odd integer >= 3"):
        focal_stats(raster, size=1)
    with pytest.raises(ValueError, match="Unknown window shape"):
        focal_stats(raster, shape="diamond")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="at least one statistic"):
        focal_stats(raster, stats=[])
    with pytest.raises(ValueError, match="Unknown focal statistic"):
        focal_stats(raster, stats=("mean", "kurtosis"))
    with pytest.raises(ValueError, match="min_valid"):
        focal_stats(raster, size=3, shape="circle", min_valid=6)
    with pytest.raises(ValueError, match="min_valid"):
        focal_stats(raster, size=3, min_valid=0)
    with pytest.raises(ValueError, match="Unknown band name"):
        focal_stats(raster, bands=["B99"])


def test_preprocess_focal_export() -> None:
    assert "focal_stats" in rf.preprocess.__all__
