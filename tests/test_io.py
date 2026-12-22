"""Unit tests for rsflow.io.raster (GeoTIFF and COG I/O)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.errors import RasterioIOError
from rasterio.transform import array_bounds
from rasterio.windows import Window

import rsflow as rf
from rsflow.io import RasterData, is_cog, read_raster, write_cog, write_raster


def test_read_raster_all_bands_and_properties(
    synthetic_tif_path: Path,
    synthetic_raster_data: RasterData,
) -> None:
    raster = read_raster(synthetic_tif_path)

    assert raster.data.ndim == 3
    assert raster.shape == (3, 32, 32)
    assert raster.count == 3
    assert raster.height == 32
    assert raster.width == 32
    assert raster.res == (10.0, 10.0)
    assert raster.bounds == array_bounds(32, 32, synthetic_raster_data.transform)
    assert raster.crs == synthetic_raster_data.crs
    assert raster.transform == synthetic_raster_data.transform
    assert raster.nodata == pytest.approx(-9999.0)
    assert raster.descriptions == ("B4", "B8", "B11")
    np.testing.assert_array_equal(raster.data, synthetic_raster_data.data)


def test_read_raster_single_band_int(
    synthetic_tif_path: Path,
    synthetic_raster_data: RasterData,
) -> None:
    raster = read_raster(str(synthetic_tif_path), bands=2)

    assert raster.data.ndim == 3
    assert raster.shape == (1, 32, 32)
    assert raster.profile["count"] == 1
    assert raster.descriptions == ("B8",)
    np.testing.assert_array_equal(raster.data[0], synthetic_raster_data.data[1])


def test_read_raster_band_subset(
    synthetic_tif_path: Path,
    synthetic_raster_data: RasterData,
) -> None:
    raster = read_raster(synthetic_tif_path, bands=[3, 1])

    assert raster.shape == (2, 32, 32)
    assert raster.profile["count"] == 2
    assert raster.descriptions == ("B11", "B4")
    np.testing.assert_array_equal(raster.data[0], synthetic_raster_data.data[2])
    np.testing.assert_array_equal(raster.data[1], synthetic_raster_data.data[0])


def test_read_raster_window_updates_transform_and_profile(
    synthetic_tif_path: Path,
    synthetic_raster_data: RasterData,
) -> None:
    window = Window(col_off=8, row_off=4, width=16, height=12)
    with rasterio.open(synthetic_tif_path) as src:
        expected_transform = src.window_transform(window)

    raster = read_raster(synthetic_tif_path, window=window)

    assert raster.shape == (3, 12, 16)
    assert raster.transform == expected_transform
    assert raster.profile["transform"] == expected_transform
    assert raster.profile["height"] == 12
    assert raster.profile["width"] == 16
    np.testing.assert_array_equal(
        raster.data,
        synthetic_raster_data.data[:, 4:16, 8:24],
    )


def test_read_raster_masked(
    synthetic_tif_path: Path,
    synthetic_raster_data: RasterData,
) -> None:
    raster = read_raster(synthetic_tif_path, masked=True)

    assert isinstance(raster.data, np.ma.MaskedArray)
    assert raster.shape == (3, 32, 32)
    expected_mask = synthetic_raster_data.data == synthetic_raster_data.nodata
    np.testing.assert_array_equal(np.ma.getmaskarray(raster.data), expected_mask)


def test_raster_data_requires_3d(synthetic_raster_data: RasterData) -> None:
    with pytest.raises(ValueError, match="3D"):
        RasterData(
            data=synthetic_raster_data.data[0],
            profile=dict(synthetic_raster_data.profile),
            crs=synthetic_raster_data.crs,
            transform=synthetic_raster_data.transform,
        )
    with pytest.raises(ValueError, match="3D"):
        RasterData(
            data=synthetic_raster_data.data[np.newaxis, ...],
            profile=dict(synthetic_raster_data.profile),
            crs=synthetic_raster_data.crs,
            transform=synthetic_raster_data.transform,
        )


def test_read_raster_file_not_found(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.tif"
    with pytest.raises(RasterioIOError):
        read_raster(missing)


def test_read_raster_invalid_band_index(synthetic_tif_path: Path) -> None:
    with pytest.raises(ValueError, match="out of bounds"):
        read_raster(synthetic_tif_path, bands=4)
    with pytest.raises(ValueError, match="must not be empty"):
        read_raster(synthetic_tif_path, bands=[])


def test_write_raster_3d_auto_mkdir_and_no_profile_mutation(
    tmp_path: Path,
    synthetic_raster_data: RasterData,
) -> None:
    out_path = tmp_path / "nested" / "dir" / "out_3d.tif"
    original_profile = dict(synthetic_raster_data.profile)
    profile_copy = dict(original_profile)

    written = write_raster(
        out_path,
        synthetic_raster_data.data,
        profile_copy,
        nodata=-9999.0,
        descriptions=("B4", "B8", "B11"),
    )

    assert written == out_path
    assert out_path.exists()
    assert profile_copy == original_profile

    reloaded = read_raster(out_path)
    assert reloaded.shape == synthetic_raster_data.shape
    assert reloaded.nodata == pytest.approx(-9999.0)
    assert reloaded.descriptions == ("B4", "B8", "B11")
    np.testing.assert_array_equal(reloaded.data, synthetic_raster_data.data)


def test_write_raster_2d_array(
    tmp_path: Path,
    synthetic_raster_data: RasterData,
) -> None:
    out_path = tmp_path / "out_2d.tif"
    band_2d = synthetic_raster_data.data[0]

    written = write_raster(
        out_path,
        band_2d,
        synthetic_raster_data.profile,
        nodata=-9999.0,
        descriptions=("RED",),
    )

    assert written == out_path
    reloaded = read_raster(out_path)
    assert reloaded.shape == (1, 32, 32)
    assert reloaded.descriptions == ("RED",)
    np.testing.assert_array_equal(reloaded.data[0], band_2d)


def test_write_raster_overwrite_false_raises(
    synthetic_tif_path: Path,
    synthetic_raster_data: RasterData,
) -> None:
    with pytest.raises(FileExistsError):
        write_raster(
            synthetic_tif_path,
            synthetic_raster_data.data,
            synthetic_raster_data.profile,
            overwrite=False,
        )


def test_write_raster_masked_array(
    tmp_path: Path,
    synthetic_tif_path: Path,
    synthetic_raster_data: RasterData,
) -> None:
    masked_raster = read_raster(synthetic_tif_path, masked=True)
    assert isinstance(masked_raster.data, np.ma.MaskedArray)

    # Explicit nodata fills masked pixels
    out_explicit = tmp_path / "masked_explicit.tif"
    write_raster(
        out_explicit,
        masked_raster.data,
        masked_raster.profile,
        nodata=-1.0,
    )
    reloaded = read_raster(out_explicit)
    mask = np.ma.getmaskarray(masked_raster.data)
    assert reloaded.nodata == pytest.approx(-1.0)
    assert np.all(reloaded.data[mask] == -1.0)
    np.testing.assert_array_equal(
        reloaded.data[~mask], synthetic_raster_data.data[~mask]
    )

    # Falls back to data.fill_value when neither nodata nor profile['nodata'] is set
    profile_no_nodata = dict(masked_raster.profile)
    profile_no_nodata.pop("nodata", None)
    filled_ma = np.ma.masked_array(
        synthetic_raster_data.data.copy(),
        mask=mask,
        fill_value=-777.0,
    )
    out_fill = tmp_path / "masked_fill_value.tif"
    write_raster(out_fill, filled_ma, profile_no_nodata)
    reloaded_fill = read_raster(out_fill)
    assert np.all(reloaded_fill.data[mask] == -777.0)


def test_write_raster_validation_errors(
    tmp_path: Path,
    synthetic_raster_data: RasterData,
) -> None:
    with pytest.raises(ValueError, match="2D.*3D"):
        write_raster(
            tmp_path / "bad_1d.tif",
            np.zeros(10, dtype=np.float32),
            synthetic_raster_data.profile,
        )
    with pytest.raises(ValueError, match="descriptions"):
        write_raster(
            tmp_path / "bad_desc.tif",
            synthetic_raster_data.data,
            synthetic_raster_data.profile,
            descriptions=("only_one",),
        )


def test_write_raster_with_cog_flag(
    tmp_path: Path,
    synthetic_large_tif_path: Path,
) -> None:
    large = read_raster(synthetic_large_tif_path)
    out_path = tmp_path / "via_write_raster_cog.tif"

    written = write_raster(
        out_path,
        large.data,
        large.profile,
        nodata=large.nodata,
        descriptions=large.descriptions,
        cog=True,
    )

    assert written == out_path
    assert is_cog(out_path) is True


def test_write_cog_and_is_cog(
    tmp_path: Path,
    synthetic_tif_path: Path,
    synthetic_large_tif_path: Path,
) -> None:
    assert is_cog(synthetic_tif_path) is False
    assert is_cog(synthetic_large_tif_path) is False

    large = read_raster(synthetic_large_tif_path)
    cog_path = tmp_path / "cog_dir" / "large_cog.tif"

    written = write_cog(
        cog_path,
        large.data,
        large.profile,
        nodata=large.nodata,
        descriptions=large.descriptions,
        compress="DEFLATE",
        blocksize=128,
        overview_resampling="nearest",
    )

    assert written == cog_path
    assert is_cog(cog_path) is True

    with rasterio.open(cog_path) as src:
        assert src.profile["tiled"] is True
        assert len(src.overviews(1)) > 0

    reloaded = read_raster(cog_path)
    assert reloaded.shape == large.shape
    assert reloaded.crs == large.crs
    assert reloaded.transform == large.transform
    assert reloaded.nodata == pytest.approx(large.nodata)
    assert reloaded.descriptions == large.descriptions
    np.testing.assert_array_equal(reloaded.data, large.data)

    with pytest.raises(FileExistsError):
        write_cog(
            cog_path,
            large.data,
            large.profile,
            blocksize=128,
            overwrite=False,
        )


def test_top_level_io_exports() -> None:
    expected = {
        "RasterData",
        "read_raster",
        "write_raster",
        "write_cog",
        "is_cog",
        "to_xarray",
        "from_xarray",
    }
    assert expected.issubset(set(rf.io.__all__))
