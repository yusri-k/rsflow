"""Unit tests for rsflow.ml.postprocess (sieve_classes and majority_filter)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from rasterio.crs import CRS
from rasterio.transform import from_origin

import rsflow as rf
from rsflow.io import RasterData, is_cog, read_raster, write_raster
from rsflow.ml import majority_filter, sieve_classes


def _make_class_raster(
    data: np.ndarray,
    *,
    nodata: int | None = -9999,
    descriptions: tuple[str | None, ...] = ("land_cover",),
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


def test_sieve_classes_removes_small_islands_and_preserves_nodata(
    tmp_path: Path,
) -> None:
    """Verify sieve_classes removes 1-3 px noise, keeps big blocks & nodata."""
    nodata = -9999
    grid = np.ones((32, 32), dtype=np.int32)
    grid[:, 16:] = 2  # Two large 32x16 blocks of classes 1 and 2

    # Inject small 1-pixel and 3-pixel noise islands inside each large block
    grid[5, 5] = 2  # 1-px noise in class 1
    grid[10, 4:7] = 3  # 3-px noise in class 1
    grid[20, 22:24] = 1  # 2-px noise in class 2

    # Inject nodata patch (including a 1-px nodata pixel)
    grid[0:2, 0:2] = nodata
    grid[15, 25] = nodata

    raster = _make_class_raster(grid, nodata=nodata)
    orig = raster.data.copy()

    out_tif = tmp_path / "sieved.tif"
    out_cog = tmp_path / "sieved_cog.tif"

    res = sieve_classes(raster, size=5, connectivity=4, out_path=out_tif)
    # Input is never mutated
    np.testing.assert_array_equal(raster.data, orig)

    assert res.shape == (1, 32, 32)
    assert res.descriptions == ("land_cover",)
    assert res.nodata == nodata
    assert out_tif.exists()

    out2d = res.data[0]
    # Small islands merged into surrounding dominant class
    assert int(out2d[5, 5]) == 1
    assert np.all(out2d[10, 4:7] == 1)
    assert np.all(out2d[20, 22:24] == 2)
    # Large blocks preserved
    assert int(out2d[12, 8]) == 1
    assert int(out2d[12, 24]) == 2
    # NoData pixels remain completely untouched
    assert np.all(out2d[0:2, 0:2] == nodata)
    assert int(out2d[15, 25]) == nodata

    # Also test reading directly from file path and writing COG
    res_cog = sieve_classes(out_tif, size=5, out_path=out_cog, cog=True)
    assert out_cog.exists()
    assert is_cog(out_cog)
    np.testing.assert_array_equal(read_raster(out_cog).data, res_cog.data)

    # overwrite=False raises FileExistsError
    with pytest.raises(FileExistsError):
        sieve_classes(raster, size=5, out_path=out_tif, overwrite=False)


def test_sieve_classes_connectivity_4_vs_8() -> None:
    """A 5-pixel diagonal chain survives connectivity=8 but is removed by 4."""
    grid = np.ones((16, 16), dtype=np.int16)
    for i in range(5):
        grid[4 + i, 4 + i] = 2

    raster = _make_class_raster(grid, nodata=None)

    res4 = sieve_classes(raster, size=4, connectivity=4)
    res8 = sieve_classes(raster, size=4, connectivity=8)

    # Under 4-connectivity each diagonal pixel is a 1-px island -> all become 1
    assert np.all(res4.data[0] == 1)
    # Under 8-connectivity the 5 diagonal pixels form one 5-px patch -> preserved
    for i in range(5):
        assert int(res8.data[0, 4 + i, 4 + i]) == 2


def test_majority_filter_smoothing_nodata_and_tie_breaking(tmp_path: Path) -> None:
    """Verify majority_filter smoothing, nodata handling, and tie-breaking."""
    nodata = -9999
    grid = np.ones((16, 16), dtype=np.int32)
    grid[8, 8] = 2  # Isolated 1-px noise
    grid[2, 2] = nodata  # Isolated nodata pixel surrounded by class 1
    grid[12:16, 12:16] = nodata  # 4x4 nodata corner block

    raster = _make_class_raster(grid, nodata=nodata)
    orig = raster.data.copy()

    out_cog = tmp_path / "maj_cog.tif"
    res_preserve = majority_filter(
        raster, size=3, preserve_nodata=True, out_path=out_cog, cog=True
    )
    np.testing.assert_array_equal(raster.data, orig)
    assert out_cog.exists()
    assert is_cog(out_cog)
    assert int(res_preserve.data[0, 8, 8]) == 1
    assert int(res_preserve.data[0, 2, 2]) == nodata
    assert np.all(res_preserve.data[0, 12:16, 12:16] == nodata)

    # With preserve_nodata=False, nodata pixel with valid neighbors gets filled,
    # while deep interior nodata pixel (no valid neighbors in 3x3) remains nodata.
    res_fill = majority_filter(raster, size=3, preserve_nodata=False)
    assert int(res_fill.data[0, 2, 2]) == 1
    assert int(res_fill.data[0, 15, 15]) == nodata

    # Tie-breaking: center pixel in a 4-vs-4+1? Make exact 4 vs 4 tie with a nodata!
    tie_grid = np.array(
        [
            [1, 1, 2],
            [1, 2, 2],
            [1, 2, nodata],
        ],
        dtype=np.int32,
    )
    # In the 3x3 window centered at (1, 1): four 1s, four 2s, one nodata.
    # Center is class 2 -> tied with best_count=4 -> must preserve original class 2.
    tie_raster = _make_class_raster(tie_grid, nodata=nodata)
    tie_out = majority_filter(tie_raster, size=3, preserve_nodata=True)
    assert int(tie_out.data[0, 1, 1]) == 2

    # Same tie with center class 1 -> must preserve original class 1.
    tie_grid_b = np.array(
        [
            [1, 1, 2],
            [1, 1, 2],
            [2, 2, nodata],
        ],
        dtype=np.int32,
    )
    tie_out_b = majority_filter(
        _make_class_raster(tie_grid_b, nodata=nodata), size=3, preserve_nodata=True
    )
    assert int(tie_out_b.data[0, 1, 1]) == 1

    with pytest.raises(FileExistsError):
        majority_filter(raster, size=3, out_path=out_cog, overwrite=False)


def test_postprocess_validation_errors(tmp_path: Path) -> None:
    """Verify clear ValueErrors on invalid inputs and float rasters."""
    int_raster = _make_class_raster(np.ones((8, 8), dtype=np.int16), nodata=None)
    float_raster = _make_class_raster(np.ones((8, 8), dtype=np.float32), nodata=None)

    # Float raster rejected by both functions
    with pytest.raises(ValueError, match="integer raster dtype"):
        sieve_classes(float_raster, size=4)
    with pytest.raises(ValueError, match="integer raster dtype"):
        majority_filter(float_raster, size=3)

    # Invalid sieve parameters
    with pytest.raises(ValueError, match="size must be an integer >= 2"):
        sieve_classes(int_raster, size=1)
    with pytest.raises(ValueError, match="connectivity must be 4 or 8"):
        sieve_classes(int_raster, size=4, connectivity=6)  # type: ignore[arg-type]

    # Invalid majority_filter window sizes
    with pytest.raises(ValueError, match="odd integer >= 3"):
        majority_filter(int_raster, size=4)
    with pytest.raises(ValueError, match="odd integer >= 3"):
        majority_filter(int_raster, size=1)

    # Out-of-bounds band index on both RasterData and file path
    tif_path = tmp_path / "cls.tif"
    write_raster(tif_path, int_raster.data, int_raster.profile)
    with pytest.raises(ValueError, match="out of bounds"):
        sieve_classes(int_raster, size=3, band=2)
    with pytest.raises(ValueError, match="out of bounds"):
        majority_filter(tif_path, size=3, band=2)


def test_ml_postprocess_exports() -> None:
    assert {"sieve_classes", "majority_filter"}.issubset(set(rf.ml.__all__))
