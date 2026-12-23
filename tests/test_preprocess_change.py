"""Unit tests for rsflow.preprocess.change (hist_match and change_vector_analysis)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from rasterio.crs import CRS
from rasterio.transform import from_origin
from scipy.stats import spearmanr

import rsflow as rf
from rsflow.io import RasterData, is_cog, read_raster
from rsflow.preprocess import (
    ThematicChangeResult,
    change_vector_analysis,
    hist_match,
    thematic_change,
)


def _make_raster(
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


def test_thematic_change_matrix_area_codes_and_summary(tmp_path: Path) -> None:
    """Verify transition matrix, hectare areas, codes, nodata, COG, and summary."""
    nodata = -9999
    # 10x10 at 10 m resolution -> 0.01 ha per pixel
    t1_arr = np.ones((1, 10, 10), dtype=np.int32)
    t1_arr[0, 5:8, :] = 2  # 30 px of Shrub
    t1_arr[0, 8:10, :] = 3  # 20 px of Open
    # 4 nodata pixels: 2 in t1, 2 in t2
    t1_arr[0, 0, 0:2] = nodata

    t2_arr = t1_arr.copy()
    t2_arr[0, 0, 0:2] = 1  # Still invalid jointly because t1 has nodata
    t2_arr[0, 0, 2:4] = nodata  # 2 additional nodata pixels in t2
    # Forest (1) -> Open (3): 10 pixels (row 1)
    t2_arr[0, 1, :] = 3
    # Shrub (2) -> Forest (1): 5 pixels (row 5, cols 0..4)
    t2_arr[0, 5, :5] = 1

    r1 = _make_raster(t1_arr, res=10.0, nodata=nodata)
    r2 = _make_raster(t2_arr, res=10.0, nodata=nodata)
    r1_orig = r1.data.copy()
    r2_orig = r2.data.copy()

    names = {1: "Forest", 2: "Shrub", 3: "Open"}
    out_cog = tmp_path / "change" / "thematic_cog.tif"
    res = thematic_change(
        r1,
        r2,
        class_names=names,
        nodata=nodata,
        out_path=out_cog,
        cog=True,
    )

    assert isinstance(res, ThematicChangeResult)
    np.testing.assert_array_equal(r1.data, r1_orig)
    np.testing.assert_array_equal(r2.data, r2_orig)

    assert res.classes == (1, 2, 3)
    assert res.class_names == names
    assert res.total_valid_pixels == 96
    assert res.changed_pixels == 15
    assert res.change_fraction == pytest.approx(15 / 96)

    # Expected transition matrix:
    # Forest(1): 50 total - 4 nodata = 46 valid -> 36 stayed 1, 10 became 3
    # Shrub(2):  30 valid -> 5 became 1, 25 stayed 2
    # Open(3):   20 valid -> 20 stayed 3
    expected_tm = np.array(
        [
            [36, 0, 10],
            [5, 25, 0],
            [0, 0, 20],
        ],
        dtype=np.int64,
    )
    np.testing.assert_array_equal(res.transition_matrix, expected_tm)
    assert res.area_matrix_ha is not None
    np.testing.assert_allclose(res.area_matrix_ha, expected_tm * 0.01, rtol=1e-7)

    # Readable decimal codes: 1 -> 3 is 103, 2 -> 1 is 201, 1 -> 1 is 101
    assert res.code_to_transition[103] == (1, 3)
    assert res.code_to_transition[201] == (2, 1)
    assert res.code_to_transition[101] == (1, 1)

    assert res.raster.shape == (2, 10, 10)
    assert res.raster.data.dtype == np.int32
    assert res.raster.descriptions == ("transition_code", "changed")
    assert np.all(res.raster.data[0, 1, :] == 103)
    assert np.all(res.raster.data[1, 1, :] == 1)
    assert np.all(res.raster.data[1, 8:10, :] == 0)
    # All 4 nodata pixels preserved across both output bands
    assert np.all(res.raster.data[:, 0, 0:4] == nodata)

    # Summary contains class names and hectare unit
    txt = res.summary()
    assert "Forest" in txt
    assert "Shrub" in txt
    assert "Open" in txt
    assert "ha" in txt

    # COG verification & overwrite=False
    assert out_cog.exists()
    assert is_cog(out_cog)
    reloaded = read_raster(out_cog)
    np.testing.assert_array_equal(reloaded.data, res.raster.data)

    with pytest.raises(FileExistsError):
        thematic_change(r1, r2, out_path=out_cog, overwrite=False)


def test_thematic_change_geographic_auto_align_negative_and_errors() -> None:
    """Verify geographic CRS, auto_align, negative codes, and validation errors."""
    # Geographic CRS -> area_matrix_ha is None
    g1 = _make_raster(
        np.ones((1, 6, 6), dtype=np.int16),
        origin_x=113.0,
        origin_y=-1.0,
        res=0.001,
        crs=CRS.from_epsg(4326),
        nodata=-9999,
    )
    g2_arr = np.ones((1, 6, 6), dtype=np.int16)
    g2_arr[0, :2, :] = 2
    g2 = _make_raster(
        g2_arr,
        origin_x=113.0,
        origin_y=-1.0,
        res=0.001,
        crs=CRS.from_epsg(4326),
        nodata=-9999,
    )
    geo_res = thematic_change(g1, g2)
    assert geo_res.area_matrix_ha is None
    assert geo_res.changed_pixels == 12
    assert "Area (ha)" not in geo_res.summary()

    # Grid mismatch -> error when auto_align=False, integer-preserving nearest when True
    p1 = _make_raster(np.ones((1, 8, 8), dtype=np.int16), res=10.0, nodata=-9999)
    p2_coarse = _make_raster(
        np.full((1, 4, 4), 2, dtype=np.int16), res=20.0, nodata=-9999
    )
    with pytest.raises(ValueError, match="auto_align"):
        thematic_change(p1, p2_coarse, auto_align=False)

    aligned_res = thematic_change(p1, p2_coarse, auto_align=True)
    assert aligned_res.classes == (1, 2)
    assert aligned_res.changed_pixels == 64
    assert aligned_res.raster.shape == (2, 8, 8)

    # Negative class codes -> safe sequential fallback without colliding with nodata
    neg1 = _make_raster(np.full((1, 4, 4), -2, dtype=np.int16), nodata=-9999)
    neg2_arr = np.full((1, 4, 4), -2, dtype=np.int16)
    neg2_arr[0, :2, :] = 5
    neg2 = _make_raster(neg2_arr, nodata=-9999)
    neg_res = thematic_change(neg1, neg2, nodata=1)
    assert neg_res.classes == (-2, 5)
    assert 1 not in neg_res.code_to_transition
    assert set(neg_res.code_to_transition.values()) == {(-2, -2), (-2, 5)}

    # Float raster rejected with clear ValueError
    flt = _make_raster(np.ones((1, 4, 4), dtype=np.float32), nodata=-9999.0)
    with pytest.raises(ValueError, match="integer categorical rasters"):
        thematic_change(flt, p1)


def test_preprocess_change_exports() -> None:
    assert {
        "hist_match",
        "change_vector_analysis",
        "ThematicChangeResult",
        "thematic_change",
    }.issubset(set(rf.preprocess.__all__))
