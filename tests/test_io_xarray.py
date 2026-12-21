"""Unit tests for the optional xarray/rioxarray bridge in rsflow.io."""

from __future__ import annotations

import sys

import numpy as np
import pytest
from rasterio import Affine

from rsflow.io import RasterData, from_xarray, to_xarray


def test_to_xarray_raises_helpful_error_when_xarray_missing(
    monkeypatch: pytest.MonkeyPatch,
    synthetic_raster_data: RasterData,
) -> None:
    monkeypatch.setitem(sys.modules, "xarray", None)
    with pytest.raises(ImportError, match=r"rsflow\[xarray\]"):
        to_xarray(synthetic_raster_data)


def test_from_xarray_raises_helpful_error_when_rioxarray_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "rioxarray", None)
    with pytest.raises(ImportError, match=r"rsflow\[xarray\]"):
        from_xarray(object())


def test_xarray_roundtrip_3d(synthetic_raster_data: RasterData) -> None:
    xr = pytest.importorskip("xarray")
    pytest.importorskip("rioxarray")

    da = to_xarray(synthetic_raster_data)

    assert isinstance(da, xr.DataArray)
    assert da.dims == ("band", "y", "x")
    assert da.shape == synthetic_raster_data.shape
    assert da.coords["band"].values.tolist() == ["B4", "B8", "B11"]
    assert da.rio.crs == synthetic_raster_data.crs
    assert da.rio.transform() == synthetic_raster_data.transform
    assert da.rio.nodata == pytest.approx(synthetic_raster_data.nodata)
    np.testing.assert_array_equal(da.values, synthetic_raster_data.data)

    restored = from_xarray(da)
    assert restored.shape == synthetic_raster_data.shape
    assert restored.crs == synthetic_raster_data.crs
    assert restored.transform == synthetic_raster_data.transform
    assert restored.nodata == pytest.approx(synthetic_raster_data.nodata)
    assert restored.descriptions == ("B4", "B8", "B11")
    np.testing.assert_array_equal(restored.data, synthetic_raster_data.data)


def test_to_xarray_band_names_and_integer_fallback(
    synthetic_raster_data: RasterData,
) -> None:
    pytest.importorskip("xarray")
    pytest.importorskip("rioxarray")

    da_named = to_xarray(synthetic_raster_data, band_names=["Red", "NIR", "SWIR"])
    assert da_named.coords["band"].values.tolist() == ["Red", "NIR", "SWIR"]
    assert from_xarray(da_named).descriptions == ("Red", "NIR", "SWIR")

    no_desc = RasterData(
        data=synthetic_raster_data.data,
        profile=dict(synthetic_raster_data.profile),
        crs=synthetic_raster_data.crs,
        transform=synthetic_raster_data.transform,
        nodata=synthetic_raster_data.nodata,
        descriptions=(),
    )
    da_int = to_xarray(no_desc)
    assert da_int.coords["band"].values.tolist() == [1, 2, 3]
    assert from_xarray(da_int).descriptions == ()


def test_from_xarray_2d_input(synthetic_raster_data: RasterData) -> None:
    pytest.importorskip("xarray")
    pytest.importorskip("rioxarray")

    da_3d = to_xarray(synthetic_raster_data)
    da_2d = da_3d.isel(band=0).drop_vars("band")

    restored = from_xarray(da_2d)
    assert restored.shape == (1, 32, 32)
    assert restored.crs == synthetic_raster_data.crs
    assert restored.transform == synthetic_raster_data.transform
    assert restored.nodata == pytest.approx(synthetic_raster_data.nodata)
    assert restored.descriptions == ()
    np.testing.assert_array_equal(restored.data[0], synthetic_raster_data.data[0])


def test_to_xarray_validation_errors(synthetic_raster_data: RasterData) -> None:
    pytest.importorskip("xarray")
    pytest.importorskip("rioxarray")

    with pytest.raises(ValueError, match="unique"):
        to_xarray(synthetic_raster_data, dims=("band", "y", "y"))

    rotated = RasterData(
        data=synthetic_raster_data.data,
        profile=dict(synthetic_raster_data.profile),
        crs=synthetic_raster_data.crs,
        transform=Affine(10.0, 2.0, 400_000.0, 1.0, -10.0, 9_200_000.0),
        nodata=synthetic_raster_data.nodata,
    )
    with pytest.raises(ValueError, match="rotated or sheared"):
        to_xarray(rotated)
