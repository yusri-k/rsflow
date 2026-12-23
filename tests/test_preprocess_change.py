"""Unit tests for rsflow.preprocess.change (hist_match and change_vector_analysis)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from rasterio.crs import CRS
from rasterio.transform import from_origin
from scipy.stats import spearmanr

import rsflow as rf
from rsflow.io import RasterData, read_raster
from rsflow.preprocess import change_vector_analysis, hist_match


def _make_raster(
    data: np.ndarray,
    *,
    origin_x: float = 400_000.0,
    origin_y: float = 9_200_000.0,
    res: float = 10.0,
    nodata: int | float | None = -9999.0,
    descriptions: tuple[str | None, ...] = (),
) -> RasterData:
    crs = CRS.from_epsg(32749)
    transform = from_origin(origin_x, origin_y, res, res)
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
        transform=transform,
        nodata=nodata,
        descriptions=descriptions,
    )


def test_hist_match_different_grids_rank_and_distribution(tmp_path: Path) -> None:
    """Match a 24x24 source onto a 32x32 reference while preserving rank & nodata."""
    rng = np.random.default_rng(123)
    nodata = -9999.0

    src_arr = rng.normal(0.20, 0.05, size=(2, 24, 24)).astype(np.float32)
    src_arr[:, :3, :3] = nodata
    source = _make_raster(
        src_arr,
        origin_x=400_000.0,
        origin_y=9_200_000.0,
        res=10.0,
        nodata=nodata,
        descriptions=("B4", "B8"),
    )

    ref_arr = rng.normal(0.60, 0.12, size=(2, 32, 32)).astype(np.float32)
    ref_arr[:, -4:, -4:] = nodata
    reference = _make_raster(
        ref_arr,
        origin_x=410_000.0,
        origin_y=9_210_000.0,
        res=20.0,
        nodata=nodata,
        descriptions=("B4", "B8"),
    )

    src_orig = source.data.copy()
    out_file = tmp_path / "hm" / "matched.tif"
    matched = hist_match(source, reference, out_path=out_file)

    np.testing.assert_array_equal(source.data, src_orig)
    assert matched.shape == source.shape
    assert matched.transform == source.transform
    assert matched.crs == source.crs
    assert matched.descriptions == ("B4", "B8")
    assert matched.data.dtype == np.float32
    assert np.all(matched.data[:, :3, :3] == nodata)
    assert out_file.exists()

    valid = np.ones((24, 24), dtype=bool)
    valid[:3, :3] = False
    for b in range(2):
        s_v = source.data[b][valid]
        m_v = matched.data[b][valid]
        r_v = reference.data[b][reference.data[b] != nodata]

        rho = float(spearmanr(s_v, m_v).statistic)
        assert rho > 0.999
        assert abs(float(np.mean(m_v)) - float(np.mean(r_v))) < 0.02
        assert abs(float(np.std(m_v)) - float(np.std(r_v))) < 0.02

    reloaded = read_raster(out_file)
    np.testing.assert_allclose(reloaded.data, matched.data, atol=1e-6)

    with pytest.raises(FileExistsError):
        hist_match(source, reference, out_path=out_file, overwrite=False)


def test_hist_match_band_subset_constant_ref_and_errors() -> None:
    """Verify band subsets, constant reference handling, and validation errors."""
    rng = np.random.default_rng(7)
    src = _make_raster(
        rng.uniform(0.1, 0.3, size=(3, 12, 12)).astype(np.float32),
        descriptions=("B4", "B8", "B11"),
    )
    ref = _make_raster(
        np.stack(
            [
                rng.uniform(0.4, 0.8, size=(12, 12)),
                np.full((12, 12), 0.55),  # constant band 2
                rng.uniform(0.2, 0.5, size=(12, 12)),
            ],
            axis=0,
        ).astype(np.float32),
        descriptions=("B4", "B8", "B11"),
    )

    sub = hist_match(src, ref, bands=[2, "b4"])
    assert sub.shape == (2, 12, 12)
    assert sub.descriptions == ("B8", "B4")
    # Constant reference band -> all valid source pixels map to 0.55
    np.testing.assert_allclose(sub.data[0], 0.55, atol=1e-6)

    # Band count mismatch when bands=None
    ref_2b = _make_raster(ref.data[:2].copy(), descriptions=("B4", "B8"))
    with pytest.raises(ValueError, match="same band count"):
        hist_match(src, ref_2b)

    # All-nodata reference raises ValueError
    ref_empty = _make_raster(
        np.full((3, 8, 8), -9999.0, dtype=np.float32),
        descriptions=("B4", "B8", "B11"),
    )
    with pytest.raises(ValueError, match="contains no valid pixels"):
        hist_match(src, ref_empty)


def test_cva_2band_analytical_quadrants_threshold_and_nodata(tmp_path: Path) -> None:
    """Verify exact 2-band CVA magnitude, 4-quadrant angles, threshold, and nodata."""
    t1_arr = np.zeros((2, 4, 4), dtype=np.float32)
    t2_arr = np.zeros((2, 4, 4), dtype=np.float32)

    # Analytical delta vectors at specific pixels
    t2_arr[:, 0, 0] = (3.0, 0.0)  # mag=3, angle=0
    t2_arr[:, 0, 1] = (0.0, 4.0)  # mag=4, angle=90
    t2_arr[:, 0, 2] = (-3.0, 0.0)  # mag=3, angle=180
    t2_arr[:, 0, 3] = (0.0, -4.0)  # mag=4, angle=270
    t2_arr[:, 1, 0] = (3.0, 4.0)  # mag=5
    t2_arr[:, 1, 1] = (0.0, 0.0)  # mag=0, angle=0

    # Nodata in t1 at (3, 0) and in t2 at (3, 1)
    nodata = -9999.0
    t1_arr[0, 3, 0] = nodata
    t2_arr[1, 3, 1] = nodata

    r1 = _make_raster(t1_arr, nodata=nodata, descriptions=("B4", "B8"))
    r2 = _make_raster(t2_arr, nodata=nodata, descriptions=("B4", "B8"))

    out_path = tmp_path / "cva" / "cva_2b.tif"
    res = change_vector_analysis(r1, r2, threshold=3.5, out_path=out_path)

    assert res.shape == (3, 4, 4)
    assert res.descriptions == ("magnitude", "angle", "change_mask")
    assert res.data.dtype == np.float32
    assert out_path.exists()

    mag, ang, cmask = res.data[0], res.data[1], res.data[2]
    assert mag[0, 0] == pytest.approx(3.0)
    assert ang[0, 0] == pytest.approx(0.0)
    assert mag[0, 1] == pytest.approx(4.0)
    assert ang[0, 1] == pytest.approx(90.0)
    assert mag[0, 2] == pytest.approx(3.0)
    assert ang[0, 2] == pytest.approx(180.0)
    assert mag[0, 3] == pytest.approx(4.0)
    assert ang[0, 3] == pytest.approx(270.0)
    assert mag[1, 0] == pytest.approx(5.0)
    assert mag[1, 1] == pytest.approx(0.0)
    assert ang[1, 1] == pytest.approx(0.0)

    # Threshold 3.5 -> pixels with mag >= 3.5 are 1.0, < 3.5 are 0.0
    assert cmask[0, 0] == pytest.approx(0.0)
    assert cmask[0, 1] == pytest.approx(1.0)
    assert cmask[0, 2] == pytest.approx(0.0)
    assert cmask[0, 3] == pytest.approx(1.0)
    assert cmask[1, 0] == pytest.approx(1.0)
    assert cmask[1, 1] == pytest.approx(0.0)

    # Nodata from either t1 or t2 propagates to all output bands
    assert np.all(res.data[:, 3, 0] == nodata)
    assert np.all(res.data[:, 3, 1] == nodata)

    with pytest.raises(FileExistsError):
        change_vector_analysis(r1, r2, out_path=out_path, overwrite=False)


def test_cva_3band_band_subset_and_auto_align() -> None:
    """Verify 3-band Euclidean magnitude, 2-band selection, and auto_align."""
    t1_3b = np.zeros((3, 16, 16), dtype=np.float32)
    t2_3b = np.zeros((3, 16, 16), dtype=np.float32)
    t2_3b[0] = 1.0
    t2_3b[1] = 2.0
    t2_3b[2] = 2.0

    r1 = _make_raster(t1_3b, res=10.0, descriptions=("B4", "B8", "B11"))
    r2 = _make_raster(t2_3b, res=10.0, descriptions=("B4", "B8", "B11"))

    # 3-band CVA -> magnitude only (sqrt(1^2 + 2^2 + 2^2) == 3.0)
    res_3b = change_vector_analysis(r1, r2)
    assert res_3b.shape == (1, 16, 16)
    assert res_3b.descriptions == ("magnitude",)
    np.testing.assert_allclose(res_3b.data[0], 3.0, atol=1e-5)

    # Selecting 2 named bands produces ("magnitude", "angle")
    res_sub = change_vector_analysis(r1, r2, bands=("B4", "B8"))
    assert res_sub.shape == (2, 16, 16)
    assert res_sub.descriptions == ("magnitude", "angle")
    np.testing.assert_allclose(res_sub.data[0], np.hypot(1.0, 2.0), atol=1e-5)

    # Different resolution grid (20 m vs 10 m)
    r2_coarse = _make_raster(
        np.stack(
            [
                np.full((8, 8), 1.0, dtype=np.float32),
                np.full((8, 8), 2.0, dtype=np.float32),
                np.full((8, 8), 2.0, dtype=np.float32),
            ],
            axis=0,
        ),
        res=20.0,
        descriptions=("B4", "B8", "B11"),
    )
    with pytest.raises(ValueError, match="auto_align"):
        change_vector_analysis(r1, r2_coarse, auto_align=False)

    res_aligned = change_vector_analysis(r1, r2_coarse, auto_align=True)
    assert res_aligned.shape == (1, 16, 16)
    assert res_aligned.transform == r1.transform
    np.testing.assert_allclose(res_aligned.data[0], 3.0, atol=1e-4)


def test_cva_validation_errors() -> None:
    """Verify ValueError on negative threshold, 1-band input, and band mismatch."""
    r2b = _make_raster(np.zeros((2, 8, 8), dtype=np.float32))
    r1b = _make_raster(np.zeros((1, 8, 8), dtype=np.float32))
    r3b = _make_raster(np.zeros((3, 8, 8), dtype=np.float32))

    with pytest.raises(ValueError, match="non-negative"):
        change_vector_analysis(r2b, r2b, threshold=-0.1)

    with pytest.raises(ValueError, match="at least 2 bands"):
        change_vector_analysis(r1b, r1b)

    with pytest.raises(ValueError, match="same band count"):
        change_vector_analysis(r2b, r3b)


def test_preprocess_change_exports() -> None:
    assert {"hist_match", "change_vector_analysis"}.issubset(set(rf.preprocess.__all__))
