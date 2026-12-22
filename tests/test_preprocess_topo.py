"""Unit tests for rsflow.preprocess.topo (slope, aspect, illumination, topo_correct)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from rasterio import Affine
from rasterio.crs import CRS
from rasterio.transform import from_origin

import rsflow as rf
from rsflow.io import RasterData, read_raster, write_raster
from rsflow.preprocess import (
    compute_illumination,
    compute_slope_aspect,
    topo_correct,
)


def _make_raster(
    data: np.ndarray,
    *,
    crs: CRS | None = None,
    transform: Affine | None = None,
    nodata: int | float | None = -9999.0,
    descriptions: tuple[str | None, ...] = (),
) -> RasterData:
    """Create a synthetic 3D RasterData in EPSG:32749 with 10 m pixels by default."""
    resolved_crs = CRS.from_epsg(32749) if crs is None else crs
    resolved_transform = (
        from_origin(400_000.0, 9_200_000.0, 10.0, 10.0)
        if transform is None
        else transform
    )
    profile = {
        "driver": "GTiff",
        "dtype": str(data.dtype),
        "nodata": nodata,
        "width": int(data.shape[2]),
        "height": int(data.shape[1]),
        "count": int(data.shape[0]),
        "crs": resolved_crs,
        "transform": resolved_transform,
    }
    return RasterData(
        data=data,
        profile=profile,
        crs=resolved_crs,
        transform=resolved_transform,
        nodata=nodata,
        descriptions=descriptions,
    )


def _make_gaussian_hill_dem(
    size: int = 32,
    res: float = 10.0,
    peak: float = 70.0,
    sigma: float = 80.0,
) -> RasterData:
    """Create a smooth synthetic Gaussian hill DEM (10 m resolution, EPSG:32749)."""
    rows, cols = np.mgrid[0:size, 0:size]
    center = (size - 1) / 2.0
    x = (cols - center) * res
    y = (rows - center) * res
    elev = 200.0 + peak * np.exp(-(x**2 + y**2) / (2.0 * sigma**2))
    return _make_raster(
        elev[np.newaxis, :, :].astype(np.float32),
        transform=from_origin(400_000.0, 9_200_000.0, res, res),
        nodata=-9999.0,
        descriptions=("DEM",),
    )


def test_analytical_slope_and_aspect_cardinal_planes() -> None:
    """Verify exact slope and downslope aspect (CW from North) on planar DEMs."""
    size = 16
    res = 10.0
    grad = 0.5  # tan(slope) = 0.5
    expected_slope = math.atan(grad)
    rows, cols = np.mgrid[0:size, 0:size].astype(np.float64)

    # South-facing plane: elevation decreases southward (increasing row index)
    south_elev = (1000.0 - rows * res * grad)[np.newaxis, :, :].astype(np.float32)
    south_dem = _make_raster(south_elev)
    slope_s, aspect_s = compute_slope_aspect(south_dem)

    assert slope_s.dtype == np.float32
    assert aspect_s.dtype == np.float32
    np.testing.assert_allclose(slope_s, expected_slope, atol=1e-5)
    np.testing.assert_allclose(aspect_s, math.pi, atol=1e-5)

    # East-facing plane: elevation decreases eastward (increasing col index)
    east_elev = (1000.0 - cols * res * grad)[np.newaxis, :, :].astype(np.float32)
    east_dem = _make_raster(east_elev)
    slope_e, aspect_e = compute_slope_aspect(east_dem)

    np.testing.assert_allclose(slope_e, expected_slope, atol=1e-5)
    np.testing.assert_allclose(aspect_e, math.pi / 2.0, atol=1e-5)

    # North-facing plane: elevation increases southward (downslope points North = 0)
    north_elev = (1000.0 + rows * res * grad)[np.newaxis, :, :].astype(np.float32)
    north_dem = _make_raster(north_elev)
    slope_n, aspect_n = compute_slope_aspect(north_dem)

    np.testing.assert_allclose(slope_n, expected_slope, atol=1e-5)
    np.testing.assert_allclose(aspect_n, 0.0, atol=1e-5)

    # West-facing plane: elevation increases eastward (downslope points West = 3*pi/2)
    west_elev = (1000.0 + cols * res * grad)[np.newaxis, :, :].astype(np.float32)
    west_dem = _make_raster(west_elev)
    slope_w, aspect_w = compute_slope_aspect(west_dem)

    np.testing.assert_allclose(slope_w, expected_slope, atol=1e-5)
    np.testing.assert_allclose(aspect_w, 1.5 * math.pi, atol=1e-5)

    # z_factor scales vertical gradient linearly
    slope_scaled, _ = compute_slope_aspect(south_dem, z_factor=2.0)
    np.testing.assert_allclose(slope_scaled, math.atan(2.0 * grad), atol=1e-5)


def test_analytical_illumination_south_vs_north_slope() -> None:
    """With sun in the South (azimuth=180, zenith=45), South slope gets higher cos_i."""
    size = 16
    res = 10.0
    slope_deg = 20.0
    grad = math.tan(math.radians(slope_deg))
    rows, _ = np.mgrid[0:size, 0:size].astype(np.float64)

    south_dem = _make_raster(
        (1000.0 - rows * res * grad)[np.newaxis, :, :].astype(np.float32)
    )
    north_dem = _make_raster(
        (1000.0 + rows * res * grad)[np.newaxis, :, :].astype(np.float32)
    )

    cos_i_south = compute_illumination(south_dem, sun_zenith=45.0, sun_azimuth=180.0)
    cos_i_north = compute_illumination(north_dem, sun_zenith=45.0, sun_azimuth=180.0)

    expected_south = math.cos(math.radians(45.0 - slope_deg))
    expected_north = math.cos(math.radians(45.0 + slope_deg))

    assert cos_i_south.dtype == np.float32
    np.testing.assert_allclose(cos_i_south, expected_south, atol=1e-5)
    np.testing.assert_allclose(cos_i_north, expected_north, atol=1e-5)
    assert float(np.mean(cos_i_south)) > float(np.mean(cos_i_north))

    # Azimuth normalization modulo 360 (-180 and 540 equal 180)
    cos_i_neg = compute_illumination(south_dem, sun_zenith=45.0, sun_azimuth=-180.0)
    cos_i_wrap = compute_illumination(south_dem, sun_zenith=45.0, sun_azimuth=540.0)
    np.testing.assert_allclose(cos_i_neg, cos_i_south, atol=1e-6)
    np.testing.assert_allclose(cos_i_wrap, cos_i_south, atol=1e-6)


@pytest.mark.parametrize("method", ["cosine", "c", "minnaert", "scs+c"])
def test_topo_correct_all_methods_reduce_illumination_effect(method: str) -> None:
    """All 4 methods substantially reduce illumination correlation and variance."""
    dem = _make_gaussian_hill_dem(size=32, res=10.0)
    sun_zenith = 40.0
    sun_azimuth = 135.0
    cos_i = compute_illumination(dem, sun_zenith=sun_zenith, sun_azimuth=sun_azimuth)

    # Synthetic 2-band reflectance with natural surface variability modulated by cos_i
    rng = np.random.default_rng(123)
    noise1 = rng.normal(0.0, 0.015, size=cos_i.shape)
    noise2 = rng.normal(0.0, 0.02, size=cos_i.shape)
    b1 = (0.008 + (0.35 + noise1) * cos_i).astype(np.float32)
    b2 = (0.008 + (0.55 + noise2) * cos_i).astype(np.float32)
    raster = _make_raster(
        np.stack([b1, b2], axis=0),
        nodata=-9999.0,
        descriptions=("RED", "NIR"),
    )
    original_copy = raster.data.copy()

    corrected = topo_correct(
        raster,
        dem,
        sun_zenith=sun_zenith,
        sun_azimuth=sun_azimuth,
        method=method.upper(),
    )

    assert corrected.data.dtype == np.float32
    assert corrected.shape == raster.shape
    assert corrected.crs == raster.crs
    assert corrected.transform == raster.transform
    assert corrected.descriptions == ("RED", "NIR")
    assert corrected.profile["dtype"] == "float32"
    np.testing.assert_array_equal(raster.data, original_copy)

    valid = np.isfinite(cos_i) & (cos_i >= 0.05)
    cos_i_v = cos_i[valid].astype(np.float64)

    for band_idx in range(2):
        before = raster.data[band_idx][valid].astype(np.float64)
        after = corrected.data[band_idx][valid].astype(np.float64)

        corr_before = abs(float(np.corrcoef(before, cos_i_v)[0, 1]))
        corr_after = abs(float(np.corrcoef(after, cos_i_v)[0, 1]))
        std_before = float(np.std(before))
        std_after = float(np.std(after))

        assert corr_before > 0.90
        assert corr_after < corr_before * 0.5
        assert std_after < std_before * 0.6


@pytest.mark.parametrize("method", ["cosine", "c", "minnaert", "scs+c"])
def test_topo_correct_flat_dem_no_crash_and_preserves_values(method: str) -> None:
    """Flat DEM (slope = 0) should never crash or produce NaN/inf."""
    flat_dem = _make_raster(np.full((1, 16, 16), 500.0, dtype=np.float32))
    rng = np.random.default_rng(12)
    refl = rng.uniform(0.1, 0.4, size=(2, 16, 16)).astype(np.float32)
    raster = _make_raster(refl, nodata=-9999.0, descriptions=("B1", "B2"))

    corrected = topo_correct(
        raster,
        flat_dem,
        sun_zenith=35.0,
        sun_azimuth=150.0,
        method=method,
    )

    assert np.all(np.isfinite(corrected.data))
    np.testing.assert_allclose(corrected.data, refl, atol=1e-5)


@pytest.mark.parametrize("method", ["cosine", "c", "minnaert", "scs+c"])
def test_topo_correct_deep_shadow_stays_finite_and_preserves_original(
    method: str,
) -> None:
    """Pixels with cos_i < min_cos_i retain original reflectance without blowup."""
    rows, _ = np.mgrid[0:16, 0:16].astype(np.float64)
    # Steep north-facing slope (~45 deg) with low sun in the South -> cos_i < 0
    elev = (500.0 + rows * 10.0 * 1.0)[np.newaxis, :, :].astype(np.float32)
    # Make lower half flatter so illuminated pixels also exist for regression
    elev[0, 8:, :] = elev[0, 8, 0]
    dem = _make_raster(elev)

    refl = np.full((1, 16, 16), 0.25, dtype=np.float32)
    raster = _make_raster(refl, nodata=-9999.0)

    cos_i = compute_illumination(dem, sun_zenith=75.0, sun_azimuth=180.0)
    shadow = cos_i < 0.05
    assert np.any(shadow)

    corrected = topo_correct(
        raster,
        dem,
        sun_zenith=75.0,
        sun_azimuth=180.0,
        method=method,
        min_cos_i=0.05,
    )

    assert np.all(np.isfinite(corrected.data))
    np.testing.assert_allclose(corrected.data[0][shadow], refl[0][shadow], atol=1e-6)


def test_topo_correct_nodata_mask_paths_and_out_path(tmp_path: Path) -> None:
    """Verify nodata propagation, custom fit mask, Path inputs, and out_path saving."""
    dem = _make_gaussian_hill_dem(size=32, res=10.0)
    dem_arr = dem.data.copy()
    dem_arr[0, :2, :2] = -9999.0
    dem = _make_raster(dem_arr, nodata=-9999.0, descriptions=("DEM",))

    sun_zenith = 40.0
    sun_azimuth = 135.0
    cos_i = compute_illumination(dem, sun_zenith=sun_zenith, sun_azimuth=sun_azimuth)

    refl = (0.05 + 0.35 * np.nan_to_num(cos_i, nan=0.5))[np.newaxis, :, :].astype(
        np.float32
    )
    # Inject raster nodata and an anomalous bright patch excluded by custom mask
    refl[0, -2:, -2:] = -9999.0
    refl[0, 20:26, 20:26] = 5.0

    fit_mask = np.ones((32, 32), dtype=bool)
    fit_mask[20:26, 20:26] = False

    raster = _make_raster(refl, nodata=-9999.0, descriptions=("NIR",))
    raster_path = write_raster(
        tmp_path / "scene.tif",
        raster.data,
        raster.profile,
        nodata=raster.nodata,
        descriptions=raster.descriptions,
    )
    dem_path = write_raster(
        tmp_path / "dem.tif",
        dem.data,
        dem.profile,
        nodata=dem.nodata,
        descriptions=dem.descriptions,
    )
    out_path = tmp_path / "out" / "corrected.tif"

    corrected = topo_correct(
        raster_path,
        dem_path,
        sun_zenith=sun_zenith,
        sun_azimuth=sun_azimuth,
        method="c",
        mask=fit_mask,
        out_path=out_path,
    )

    assert out_path.exists()
    # Both DEM nodata and raster nodata pixels must be filled with raster.nodata
    assert np.all(corrected.data[0, :2, :2] == -9999.0)
    assert np.all(corrected.data[0, -2:, -2:] == -9999.0)

    # On clean masked-in pixels, C-correction fitted on clean sample recovers flat ~0.35
    clean = fit_mask & np.isfinite(cos_i) & (cos_i >= 0.05) & (refl[0] != -9999.0)
    assert float(np.std(corrected.data[0][clean])) < 1e-3

    reloaded = read_raster(out_path)
    assert reloaded.descriptions == ("NIR",)
    np.testing.assert_allclose(reloaded.data, corrected.data, atol=1e-6)

    with pytest.raises(FileExistsError):
        topo_correct(
            raster_path,
            dem_path,
            sun_zenith=sun_zenith,
            sun_azimuth=sun_azimuth,
            out_path=out_path,
            overwrite=False,
        )

    # When raster.nodata is None, nodata pixels from DEM become NaN
    raster_no_nodata = _make_raster(refl, nodata=None, descriptions=("NIR",))
    corrected_nan = topo_correct(
        raster_no_nodata,
        dem,
        sun_zenith=sun_zenith,
        sun_azimuth=sun_azimuth,
        method="cosine",
    )
    assert corrected_nan.nodata is None
    assert np.all(np.isnan(corrected_nan.data[0, :2, :2]))


def test_topo_validation_errors() -> None:
    """Verify clear ValueError messages for invalid DEM, grids, angles, and params."""
    dem = _make_gaussian_hill_dem(size=16, res=10.0)
    raster = _make_raster(np.full((2, 16, 16), 0.3, dtype=np.float32))

    # Multi-band DEM
    multi_dem = _make_raster(np.full((2, 16, 16), 100.0, dtype=np.float32))
    with pytest.raises(ValueError, match="single-band"):
        compute_slope_aspect(multi_dem)

    # Geographic CRS DEM
    geo_dem = _make_raster(
        np.full((1, 16, 16), 100.0, dtype=np.float32),
        crs=CRS.from_epsg(4326),
        transform=from_origin(110.0, -7.0, 0.0001, 0.0001),
    )
    with pytest.raises(ValueError, match="projected CRS"):
        compute_slope_aspect(geo_dem)

    # Invalid solar zenith
    for bad_zenith in (-0.1, 90.0, 120.0):
        with pytest.raises(ValueError, match="sun_zenith"):
            compute_illumination(dem, sun_zenith=bad_zenith, sun_azimuth=180.0)

    # Grid mismatch between raster and DEM
    other_dem = _make_gaussian_hill_dem(size=20, res=10.0)
    with pytest.raises(ValueError, match="align_to_reference"):
        topo_correct(raster, other_dem, sun_zenith=40.0, sun_azimuth=135.0)

    # Invalid method
    with pytest.raises(ValueError, match="Unknown topographic correction method"):
        topo_correct(
            raster,
            dem,
            sun_zenith=40.0,
            sun_azimuth=135.0,
            method="unknown",
        )

    # Invalid min_cos_i
    with pytest.raises(ValueError, match="min_cos_i"):
        topo_correct(
            raster,
            dem,
            sun_zenith=40.0,
            sun_azimuth=135.0,
            min_cos_i=0.0,
        )

    # Invalid mask shape or dtype
    with pytest.raises(ValueError, match="mask must be a 2D"):
        topo_correct(
            raster,
            dem,
            sun_zenith=40.0,
            sun_azimuth=135.0,
            mask=np.ones((8, 8), dtype=bool),
        )
    with pytest.raises(ValueError, match="boolean dtype"):
        topo_correct(
            raster,
            dem,
            sun_zenith=40.0,
            sun_azimuth=135.0,
            mask=np.ones((16, 16), dtype=np.uint8),
        )


def test_preprocess_topo_exports() -> None:
    expected = {
        "align_to_reference",
        "align_rasters",
        "compute_slope_aspect",
        "compute_illumination",
        "topo_correct",
    }
    assert expected.issubset(set(rf.preprocess.__all__))
