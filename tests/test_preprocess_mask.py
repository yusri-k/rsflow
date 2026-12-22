"""Unit tests for rsflow.preprocess.mask (cloud masking and reflectance scaling)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from rasterio import Affine
from rasterio.crs import CRS
from rasterio.transform import from_origin

import rsflow as rf
from rsflow.io import RasterData, read_raster, write_raster
from rsflow.preprocess import (
    apply_mask,
    mask_landsat_qa,
    mask_sentinel2_scl,
    scale_reflectance,
)


def _make_raster(
    data: np.ndarray,
    *,
    crs: CRS | None = None,
    transform: Affine | None = None,
    nodata: int | float | None = -9999.0,
    descriptions: tuple[str | None, ...] = (),
) -> RasterData:
    """Build a synthetic 3D RasterData in EPSG:32749 with 10 m pixels."""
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


def test_apply_mask_basic_non_mutating_and_out_path(
    tmp_path: Path,
    synthetic_raster_data: RasterData,
) -> None:
    """apply_mask masks all bands, preserves input, updates nodata, and saves files."""
    original_data = synthetic_raster_data.data.copy()
    original_profile = dict(synthetic_raster_data.profile)

    invalid_mask = np.zeros((32, 32), dtype=bool)
    invalid_mask[10:15, 10:15] = True

    out_path = tmp_path / "masked" / "out.tif"
    masked = apply_mask(
        synthetic_raster_data,
        invalid_mask,
        nodata=-1.0,
        out_path=out_path,
    )

    # Input object must remain untouched
    np.testing.assert_array_equal(synthetic_raster_data.data, original_data)
    assert synthetic_raster_data.profile == original_profile

    assert masked.nodata == pytest.approx(-1.0)
    assert masked.descriptions == synthetic_raster_data.descriptions
    assert np.all(masked.data[:, 10:15, 10:15] == -1.0)
    # Previously nodata pixels (-9999.0 at [:4, :4]) are also updated to new nodata
    assert np.all(masked.data[:, :4, :4] == -1.0)
    # Valid unmasked pixels keep original values
    np.testing.assert_array_equal(
        masked.data[:, 20:25, 20:25],
        original_data[:, 20:25, 20:25],
    )

    assert out_path.exists()
    reloaded = read_raster(out_path)
    np.testing.assert_array_equal(reloaded.data, masked.data)

    with pytest.raises(FileExistsError):
        apply_mask(
            synthetic_raster_data,
            invalid_mask,
            out_path=out_path,
            overwrite=False,
        )


def test_apply_mask_promotes_to_float32_nan_when_nodata_none() -> None:
    """Integer raster with nodata=None is safely promoted to float32 + NaN."""
    arr = np.full((2, 8, 8), 2500, dtype=np.uint16)
    raster = _make_raster(arr, nodata=None, descriptions=("B4", "B8"))
    invalid_mask = np.zeros((8, 8), dtype=bool)
    invalid_mask[0, 0] = True

    masked = apply_mask(raster, invalid_mask)

    assert masked.data.dtype == np.float32
    assert masked.profile["dtype"] == "float32"
    assert np.isnan(masked.nodata)  # type: ignore[arg-type]
    assert np.all(np.isnan(masked.data[:, 0, 0]))
    np.testing.assert_allclose(masked.data[:, 1:, 1:], 2500.0)


def test_apply_mask_validation_errors(synthetic_raster_data: RasterData) -> None:
    """Invalid mask dimensions, shape, or non-boolean dtype raise ValueError."""
    with pytest.raises(ValueError, match="2D array"):
        apply_mask(synthetic_raster_data, np.zeros((1, 32, 32), dtype=bool))
    with pytest.raises(ValueError, match="2D array"):
        apply_mask(synthetic_raster_data, np.zeros((16, 16), dtype=bool))
    with pytest.raises(ValueError, match="boolean dtype"):
        apply_mask(synthetic_raster_data, np.zeros((32, 32), dtype=np.uint8))


def test_mask_sentinel2_scl_classes_flags_and_input_types(tmp_path: Path) -> None:
    """Test SCL class masking, snow/dark flags, and RasterData/Path/ndarray inputs."""
    height, width = 4, 4
    data = np.full((2, height, width), 0.4, dtype=np.float32)
    raster = _make_raster(data, nodata=-9999.0, descriptions=("B4", "B8"))

    # Layout covering all key Sentinel-2 SCL classes
    scl_2d = np.array(
        [
            [0, 1, 2, 3],  # no_data, defective, dark, cloud_shadow
            [4, 5, 6, 7],  # vegetation, bare_soil, water, unclassified
            [8, 9, 10, 11],  # cloud_med, cloud_high, cirrus, snow
            [4, 5, 6, 255],  # valid classes + SCL nodata (255)
        ],
        dtype=np.uint8,
    )
    scl_raster = _make_raster(
        scl_2d[np.newaxis, :, :],
        nodata=255,
        descriptions=("SCL",),
    )
    scl_path = write_raster(
        tmp_path / "scl.tif",
        scl_raster.data,
        scl_raster.profile,
        nodata=255,
    )

    # Test with RasterData, Path, and 2D ndarray
    res_raster = mask_sentinel2_scl(raster, scl_raster)
    res_path = mask_sentinel2_scl(raster, scl_path)
    np.testing.assert_array_equal(res_raster.data, res_path.data)

    # Valid classes 4 (veg), 5 (soil), 6 (water), 7, 2 (dark), 11 (snow) stay intact
    for r, c in [
        (0, 2),
        (1, 0),
        (1, 1),
        (1, 2),
        (1, 3),
        (2, 3),
        (3, 0),
        (3, 1),
        (3, 2),
    ]:
        assert np.all(res_raster.data[:, r, c] == pytest.approx(0.4))

    # Default invalid classes (0, 1, 3, 8, 9, 10) + SCL nodata (255) become nodata
    for r, c in [(0, 0), (0, 1), (0, 3), (2, 0), (2, 1), (2, 2), (3, 3)]:
        assert np.all(res_raster.data[:, r, c] == -9999.0)

    # 2D ndarray input + mask_snow=True and mask_dark=True
    res_snow = mask_sentinel2_scl(raster, scl_2d, mask_snow=True)
    assert np.all(res_snow.data[:, 2, 3] == -9999.0)  # class 11 masked
    assert np.all(res_snow.data[:, 0, 2] == pytest.approx(0.4))  # class 2 kept

    res_dark = mask_sentinel2_scl(raster, scl_2d, mask_dark=True)
    assert np.all(res_dark.data[:, 0, 2] == -9999.0)  # class 2 masked
    assert np.all(res_dark.data[:, 2, 3] == pytest.approx(0.4))  # class 11 kept

    # Grid / CRS mismatch raises ValueError suggesting align_to_reference
    wrong_crs_scl = _make_raster(
        scl_2d[np.newaxis, :, :],
        crs=CRS.from_epsg(32750),
        nodata=255,
    )
    with pytest.raises(ValueError, match="align_to_reference"):
        mask_sentinel2_scl(raster, wrong_crs_scl)

    wrong_size_scl = _make_raster(np.full((1, 8, 8), 4, dtype=np.uint8), nodata=255)
    with pytest.raises(ValueError, match="align_to_reference"):
        mask_sentinel2_scl(raster, wrong_size_scl)


def test_mask_landsat_qa_bitflags_snow_and_dtype_validation() -> None:
    """Verify Landsat C2 QA_PIXEL bitmask handling and integer dtype enforcement."""
    clear = 21824  # Standard Landsat C2 clear land pixel (bits 0-5 all 0)
    qa = np.array(
        [
            [clear, clear | 1, clear | 2, clear | 4],  # clear, fill, dilated, cirrus
            [clear | 8, clear | 16, clear | 32, clear | 8 | 16],  # cloud, shadow, snow
        ],
        dtype=np.uint16,
    )
    data = np.full((2, 2, 4), 0.3, dtype=np.float32)
    raster = _make_raster(data, nodata=-9999.0, descriptions=("SR_B4", "SR_B5"))

    # Default: snow (bit 5 = 32) is kept; bits 0-4 are masked
    res_default = mask_landsat_qa(raster, qa)
    assert np.all(res_default.data[:, 0, 0] == pytest.approx(0.3))  # clear
    assert np.all(res_default.data[:, 1, 2] == pytest.approx(0.3))  # snow kept
    for r, c in [(0, 1), (0, 2), (0, 3), (1, 0), (1, 1), (1, 3)]:
        assert np.all(res_default.data[:, r, c] == -9999.0)

    # mask_snow=True also masks bit 5
    res_snow = mask_landsat_qa(raster, qa, mask_snow=True)
    assert np.all(res_snow.data[:, 0, 0] == pytest.approx(0.3))
    assert np.all(res_snow.data[:, 1, 2] == -9999.0)

    # Floating-point QA band must raise ValueError
    qa_float = qa.astype(np.float32)
    with pytest.raises(ValueError, match="integer dtype"):
        mask_landsat_qa(raster, qa_float)


def test_scale_reflectance_presets_custom_clip_and_nodata(tmp_path: Path) -> None:
    """Verify Sentinel-2, Sentinel-2 PB04, Landsat C2, custom scaling, and nodata."""
    # Sentinel-2 standard (scale=1e-4, offset=0.0)
    s2_dn = np.array([[[2500, 0], [5000, 12000]]], dtype=np.uint16)
    s2_raster = _make_raster(s2_dn, nodata=0, descriptions=("B4",))
    s2_orig = s2_raster.data.copy()

    s2_scaled = scale_reflectance(s2_raster, sensor="SENTINEL2")
    np.testing.assert_array_equal(s2_raster.data, s2_orig)
    assert s2_scaled.data.dtype == np.float32
    assert s2_scaled.descriptions == ("B4",)
    assert s2_scaled.data[0, 0, 0] == pytest.approx(0.25)
    assert s2_scaled.data[0, 0, 1] == pytest.approx(0.0)  # nodata preserved unscaled
    assert s2_scaled.data[0, 1, 0] == pytest.approx(0.50)
    assert s2_scaled.data[0, 1, 1] == pytest.approx(1.0)  # clipped from 1.2 to 1.0

    # Sentinel-2 PB04 (scale=1e-4, offset=-0.1)
    pb04_dn = np.array([[[1000, 6000], [500, 0]]], dtype=np.uint16)
    pb04_raster = _make_raster(pb04_dn, nodata=0, descriptions=("B8",))

    pb04_clipped = scale_reflectance(
        pb04_raster,
        sensor="sentinel2_pb04",
        clip=(0.0, 1.0),
        nodata=-9999.0,
    )
    assert pb04_clipped.data[0, 0, 0] == pytest.approx(0.0)
    assert pb04_clipped.data[0, 0, 1] == pytest.approx(0.5)
    assert pb04_clipped.data[0, 1, 0] == pytest.approx(0.0)  # -0.05 clipped to 0.0
    assert pb04_clipped.data[0, 1, 1] == pytest.approx(-9999.0)  # nodata preserved

    pb04_unclipped = scale_reflectance(
        pb04_raster,
        sensor="sentinel2_l2a_pb04",
        clip=None,
        nodata=-9999.0,
    )
    assert pb04_unclipped.data[0, 1, 0] == pytest.approx(-0.05)
    assert pb04_unclipped.data[0, 1, 1] == pytest.approx(-9999.0)

    # Landsat C2 SR (scale=2.75e-5, offset=-0.2)
    l8_dn = np.array([[[10909, 20000], [0, 30000]]], dtype=np.uint16)
    l8_raster = _make_raster(l8_dn, nodata=0, descriptions=("SR_B4",))
    out_path = tmp_path / "l8_sr.tif"

    l8_scaled = scale_reflectance(
        l8_raster,
        sensor="landsat_c2",
        nodata=-9999.0,
        out_path=out_path,
    )
    assert l8_scaled.data[0, 0, 0] == pytest.approx(0.10, abs=1e-4)
    assert l8_scaled.data[0, 0, 1] == pytest.approx(0.35, abs=1e-4)
    assert l8_scaled.data[0, 1, 0] == pytest.approx(-9999.0)  # nodata not scaled
    assert out_path.exists()

    # Custom scale/offset without sensor (and nodata=None -> NaN)
    raw = np.array([[[100.0, np.nan], [200.0, 300.0]]], dtype=np.float32)
    raw_raster = _make_raster(raw, nodata=None)
    custom = scale_reflectance(raw_raster, scale=0.002, offset=0.05, clip=None)
    assert custom.data[0, 0, 0] == pytest.approx(0.25)
    assert np.isnan(custom.data[0, 0, 1])
    assert custom.data[0, 1, 0] == pytest.approx(0.45)
    assert custom.data[0, 1, 1] == pytest.approx(0.65)


def test_scale_reflectance_validation_errors(synthetic_raster_data: RasterData) -> None:
    """Verify clear ValueError messages for invalid sensor, missing scale, bad clip."""
    with pytest.raises(ValueError, match="Unknown sensor preset"):
        scale_reflectance(synthetic_raster_data, sensor="modis_unknown")

    with pytest.raises(ValueError, match="Either 'sensor' or 'scale'"):
        scale_reflectance(synthetic_raster_data)

    with pytest.raises(ValueError, match="vmin < vmax"):
        scale_reflectance(synthetic_raster_data, sensor="sentinel2", clip=(1.0, 1.0))

    with pytest.raises(ValueError, match="vmin < vmax"):
        scale_reflectance(synthetic_raster_data, sensor="sentinel2", clip=(1.0, 0.0))


def test_preprocess_mask_exports() -> None:
    expected = {
        "align_to_reference",
        "align_rasters",
        "compute_slope_aspect",
        "compute_illumination",
        "topo_correct",
        "apply_mask",
        "mask_sentinel2_scl",
        "mask_landsat_qa",
        "scale_reflectance",
    }
    assert expected.issubset(set(rf.preprocess.__all__))
