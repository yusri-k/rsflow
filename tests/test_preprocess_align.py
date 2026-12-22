"""Unit tests for rsflow.preprocess.align."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.transform import from_bounds, from_origin
from rasterio.warp import transform_bounds

import rsflow as rf
from rsflow.io import RasterData, read_raster, write_raster
from rsflow.preprocess import align_rasters, align_to_reference


def _make_raster(
    data: np.ndarray,
    *,
    crs: CRS | None,
    transform: object,
    nodata: int | float | None = None,
    descriptions: tuple[str | None, ...] = (),
) -> RasterData:
    """Build an in-memory 3D RasterData for synthetic alignment tests."""
    profile = {
        "driver": "GTiff",
        "dtype": str(data.dtype),
        "nodata": nodata,
        "width": int(data.shape[2]),
        "height": int(data.shape[1]),
        "count": int(data.shape[0]),
        "crs": crs,
        "transform": transform,
    }
    return RasterData(
        data=data,
        profile=profile,
        crs=crs,
        transform=transform,  # type: ignore[arg-type]
        nodata=nodata,
        descriptions=descriptions,
    )


def test_align_different_resolution(synthetic_raster_data: RasterData) -> None:
    """Align a 20 m raster onto a 10 m reference grid."""
    src_data = np.stack(
        [
            np.full((16, 16), 0.25, dtype=np.float32),
            np.full((16, 16), 0.75, dtype=np.float32),
        ],
        axis=0,
    )
    src_transform = from_origin(400_000.0, 9_200_000.0, 20.0, 20.0)
    source = _make_raster(
        src_data,
        crs=synthetic_raster_data.crs,
        transform=src_transform,
        nodata=-9999.0,
        descriptions=("B11", "B12"),
    )

    aligned = align_to_reference(source, synthetic_raster_data, resampling="bilinear")

    assert aligned.crs == synthetic_raster_data.crs
    assert aligned.transform == synthetic_raster_data.transform
    assert aligned.height == synthetic_raster_data.height
    assert aligned.width == synthetic_raster_data.width
    assert aligned.count == 2
    assert aligned.descriptions == ("B11", "B12")
    assert aligned.nodata == pytest.approx(-9999.0)
    assert aligned.profile["height"] == synthetic_raster_data.height
    assert aligned.profile["width"] == synthetic_raster_data.width
    assert aligned.profile["transform"] == synthetic_raster_data.transform
    np.testing.assert_allclose(aligned.data[0], 0.25, atol=1e-5)
    np.testing.assert_allclose(aligned.data[1], 0.75, atol=1e-5)


def test_align_different_crs_fills_outside_with_nodata(
    synthetic_raster_data: RasterData,
) -> None:
    """Align an EPSG:4326 raster covering half of an EPSG:32749 reference grid."""
    ref = synthetic_raster_data
    left, bottom, right, top = ref.bounds
    mid_x = (left + right) / 2.0

    # Cover only the western half of the reference extent in EPSG:4326
    wgs84 = CRS.from_epsg(4326)
    lon_min, lat_min, lon_max, lat_max = transform_bounds(
        ref.crs, wgs84, left, bottom, mid_x, top
    )
    src_data = np.full((1, 24, 24), 42.0, dtype=np.float32)
    src_transform = from_bounds(lon_min, lat_min, lon_max, lat_max, 24, 24)
    source = _make_raster(
        src_data,
        crs=wgs84,
        transform=src_transform,
        nodata=-9999.0,
        descriptions=("ELEV",),
    )

    aligned = align_to_reference(source, ref, resampling=Resampling.bilinear)

    assert aligned.crs == ref.crs
    assert aligned.transform == ref.transform
    assert aligned.shape == (1, ref.height, ref.width)
    assert aligned.descriptions == ("ELEV",)

    # Western pixels overlap source; eastern edge lies outside and must be nodata
    assert np.any(np.isclose(aligned.data[0, :, :10], 42.0, atol=1e-3))
    assert np.all(aligned.data[0, :, -6:] == -9999.0)

    # Also verify NaN dst_nodata on floating-point raster
    aligned_nan = align_to_reference(source, ref, dst_nodata=float("nan"))
    assert np.isnan(aligned_nan.nodata)  # type: ignore[arg-type]
    assert np.all(np.isnan(aligned_nan.data[0, :, -6:]))


def test_align_identical_grid_no_reinterpolation_or_mutation(
    synthetic_raster_data: RasterData,
) -> None:
    """Identical grid returns an exact copy without mutating the source."""
    original_data = synthetic_raster_data.data.copy()
    original_profile = dict(synthetic_raster_data.profile)

    aligned = align_to_reference(
        synthetic_raster_data,
        synthetic_raster_data,
        resampling="CUBIC",
    )

    assert aligned is not synthetic_raster_data
    assert aligned.data is not synthetic_raster_data.data
    np.testing.assert_array_equal(aligned.data, original_data)

    # Mutating the output must not affect the source object
    aligned.data[0, 0, 0] = 12345.0
    np.testing.assert_array_equal(synthetic_raster_data.data, original_data)
    assert synthetic_raster_data.profile == original_profile


def test_align_rasters_mixed_inputs_default_ref_and_per_raster_resampling(
    synthetic_tif_path: Path,
    synthetic_raster_data: RasterData,
) -> None:
    """Align mixed Path + RasterData inputs with per-raster resampling."""
    # Coarse 20 m continuous raster
    cont_data = np.full((1, 16, 16), 0.6, dtype=np.float32)
    coarse_transform = from_origin(400_000.0, 9_200_000.0, 20.0, 20.0)
    cont_raster = _make_raster(
        cont_data,
        crs=synthetic_raster_data.crs,
        transform=coarse_transform,
        nodata=-9999.0,
        descriptions=("NDVI",),
    )

    # Coarse 20 m categorical uint8 raster with discrete classes {1, 2, 3}
    cat_data = np.ones((1, 16, 16), dtype=np.uint8)
    cat_data[0, :8, 8:] = 2
    cat_data[0, 8:, :] = 3
    cat_raster = _make_raster(
        cat_data,
        crs=synthetic_raster_data.crs,
        transform=coarse_transform,
        nodata=0,
        descriptions=("CLASS",),
    )

    aligned = align_rasters(
        [synthetic_tif_path, cont_raster, cat_raster],
        reference=None,
        resampling=["bilinear", "bilinear", "nearest"],
    )

    assert len(aligned) == 3
    ref_grid = aligned[0]
    for item in aligned:
        assert item.crs == ref_grid.crs
        assert item.transform == ref_grid.transform
        assert item.height == ref_grid.height
        assert item.width == ref_grid.width

    # Nearest resampling must preserve discrete integer classes exactly
    assert aligned[2].data.dtype == np.uint8
    assert set(np.unique(aligned[2].data)).issubset({1, 2, 3})


def test_align_save_to_file_and_overwrite_guard(
    tmp_path: Path,
    synthetic_tif_path: Path,
    synthetic_raster_data: RasterData,
) -> None:
    """Verify out_path, out_dir unique naming, and overwrite=False behavior."""
    out_file = tmp_path / "single" / "aligned.tif"
    aligned = align_to_reference(
        synthetic_tif_path,
        synthetic_raster_data,
        out_path=out_file,
    )
    assert out_file.exists()
    reloaded = read_raster(out_file)
    assert reloaded.shape == aligned.shape
    assert reloaded.descriptions == aligned.descriptions
    np.testing.assert_array_equal(reloaded.data, aligned.data)

    with pytest.raises(FileExistsError):
        align_to_reference(
            synthetic_tif_path,
            synthetic_raster_data,
            out_path=out_file,
            overwrite=False,
        )

    # Two distinct files sharing the same stem plus an in-memory RasterData
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    path_a = write_raster(
        dir_a / "scene.tif",
        synthetic_raster_data.data,
        synthetic_raster_data.profile,
        nodata=synthetic_raster_data.nodata,
    )
    path_b = write_raster(
        dir_b / "scene.tif",
        synthetic_raster_data.data,
        synthetic_raster_data.profile,
        nodata=synthetic_raster_data.nodata,
    )

    out_dir = tmp_path / "batch_out"
    results = align_rasters(
        [path_a, path_b, synthetic_raster_data],
        reference=synthetic_raster_data,
        out_dir=out_dir,
    )
    assert len(results) == 3
    written_files = sorted(p.name for p in out_dir.glob("*.tif"))
    assert written_files == [
        "raster_2_aligned.tif",
        "scene_1_aligned.tif",
        "scene_aligned.tif",
    ]

    with pytest.raises(FileExistsError):
        align_rasters(
            [path_a],
            reference=synthetic_raster_data,
            out_dir=out_dir,
            overwrite=False,
        )


def test_align_error_cases(synthetic_raster_data: RasterData) -> None:
    """Verify validation errors for invalid inputs and parameters."""
    with pytest.raises(ValueError, match="at least one raster"):
        align_rasters([])

    no_crs = _make_raster(
        synthetic_raster_data.data.copy(),
        crs=None,
        transform=synthetic_raster_data.transform,
    )
    with pytest.raises(ValueError, match="source raster must define a CRS"):
        align_to_reference(no_crs, synthetic_raster_data)
    with pytest.raises(ValueError, match="reference raster must define a CRS"):
        align_to_reference(synthetic_raster_data, no_crs)

    with pytest.raises(ValueError, match="Unknown resampling method"):
        align_to_reference(
            synthetic_raster_data,
            synthetic_raster_data,
            resampling="invalid_kernel",
        )

    with pytest.raises(ValueError, match="Length of resampling"):
        align_rasters(
            [synthetic_raster_data, synthetic_raster_data],
            resampling=["nearest"],
        )

    int_raster = _make_raster(
        np.ones((1, 16, 16), dtype=np.uint8),
        crs=synthetic_raster_data.crs,
        transform=from_origin(400_000.0, 9_200_000.0, 20.0, 20.0),
    )
    with pytest.raises(ValueError, match="non-finite nodata"):
        align_to_reference(
            int_raster,
            synthetic_raster_data,
            dst_nodata=float("nan"),
        )


def test_preprocess_exports() -> None:
    assert {"align_to_reference", "align_rasters"}.issubset(set(rf.preprocess.__all__))
