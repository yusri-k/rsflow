"""Unit tests for rsflow.preprocess.transform (normalize_raster and raster_pca)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from rasterio.crs import CRS
from rasterio.transform import from_origin

import rsflow as rf
from rsflow.io import RasterData, is_cog, read_raster, write_raster
from rsflow.preprocess import PCAResult, normalize_raster, raster_pca


def _make_correlated_4band_64x64() -> tuple[RasterData, np.ndarray]:
    """Create a 64x64 4-band raster driven by 2 latent signals plus nodata."""
    height, width = 64, 64
    rng = np.random.default_rng(303)
    rows, cols = np.mgrid[0:height, 0:width].astype(np.float64)

    # Two independent spatial latent signals
    s1 = np.sin(rows / 8.0) + np.cos(cols / 10.0)
    s2 = (rows / height) - 0.5 * (cols / width)

    b1 = (1.0 * s1 + 0.2 * s2 + rng.normal(0.0, 0.03, (height, width))).astype(
        np.float32
    )
    b2 = (0.8 * s1 - 0.1 * s2 + rng.normal(0.0, 0.03, (height, width))).astype(
        np.float32
    )
    b3 = (-0.2 * s1 + 1.2 * s2 + rng.normal(0.0, 0.03, (height, width))).astype(
        np.float32
    )
    b4 = (0.5 * s1 + 0.9 * s2 + rng.normal(0.0, 0.03, (height, width))).astype(
        np.float32
    )

    data = np.stack([b1, b2, b3, b4], axis=0)
    nodata = -9999.0
    # Full 24x24 nodata corner + interior nodata patch
    data[:, :24, :24] = nodata
    data[:, 50:54, 50:54] = nodata
    valid_mask = np.ones((height, width), dtype=bool)
    valid_mask[:24, :24] = False
    valid_mask[50:54, 50:54] = False

    crs = CRS.from_epsg(32749)
    transform = from_origin(400_000.0, 9_200_000.0, 10.0, 10.0)
    profile = {
        "driver": "GTiff",
        "dtype": "float32",
        "nodata": nodata,
        "width": width,
        "height": height,
        "count": 4,
        "crs": crs,
        "transform": transform,
    }
    raster = RasterData(
        data=data,
        profile=profile,
        crs=crs,
        transform=transform,
        nodata=nodata,
        descriptions=("B2", "B3", "B4", "B8"),
    )
    return raster, valid_mask


def test_normalize_raster_zscore_minmax_percentile_and_constant(
    tmp_path: Path,
) -> None:
    """Verify zscore, minmax, percentile clip/unclip, constant band, and out_path."""
    rng = np.random.default_rng(55)
    b1 = rng.normal(50.0, 10.0, size=(16, 16)).astype(np.float32)
    b2 = rng.uniform(10.0, 20.0, size=(16, 16)).astype(np.float32)
    b3 = np.full((16, 16), 7.5, dtype=np.float32)  # constant band

    # Inject extreme outliers in b1 and nodata in [:2, :2]
    b1[8, 8] = 5000.0
    b1[9, 9] = -5000.0
    nodata = -9999.0
    data = np.stack([b1, b2, b3], axis=0)
    data[:, :2, :2] = nodata

    crs = CRS.from_epsg(32749)
    transform = from_origin(400_000.0, 9_200_000.0, 10.0, 10.0)
    raster = RasterData(
        data=data,
        profile={
            "driver": "GTiff",
            "dtype": "float32",
            "nodata": nodata,
            "width": 16,
            "height": 16,
            "count": 3,
            "crs": crs,
            "transform": transform,
        },
        crs=crs,
        transform=transform,
        nodata=nodata,
        descriptions=("B1", "B2", "CONST"),
    )
    orig_copy = raster.data.copy()
    valid = np.ones((16, 16), dtype=bool)
    valid[:2, :2] = False

    # z-score
    z = normalize_raster(raster, method="zscore")
    np.testing.assert_array_equal(raster.data, orig_copy)
    assert z.descriptions == ("B1", "B2", "CONST")
    assert z.data.dtype == np.float32
    assert np.all(z.data[:, :2, :2] == nodata)
    assert float(np.mean(z.data[0][valid])) == pytest.approx(0.0, abs=1e-5)
    assert float(np.std(z.data[0][valid])) == pytest.approx(1.0, abs=1e-5)
    assert float(np.mean(z.data[1][valid])) == pytest.approx(0.0, abs=1e-5)
    assert float(np.std(z.data[1][valid])) == pytest.approx(1.0, abs=1e-5)
    # Constant band -> 0.0 on valid pixels, finite
    assert np.all(z.data[2][valid] == 0.0)

    # min-max
    mm = normalize_raster(raster, method="minmax")
    assert float(np.min(mm.data[1][valid])) == pytest.approx(0.0, abs=1e-6)
    assert float(np.max(mm.data[1][valid])) == pytest.approx(1.0, abs=1e-6)
    assert np.all(mm.data[2][valid] == 0.0)
    assert np.all(mm.data[:, :2, :2] == nodata)

    # percentile stretch (clipped vs unclipped) + out_path
    out_file = tmp_path / "norm" / "pct.tif"
    pct_clip = normalize_raster(
        raster,
        method="percentile",
        percentiles=(2.0, 98.0),
        clip=True,
        out_path=out_file,
    )
    assert out_file.exists()
    assert float(np.min(pct_clip.data[0][valid])) >= 0.0
    assert float(np.max(pct_clip.data[0][valid])) <= 1.0
    assert np.all(pct_clip.data[2][valid] == 0.0)

    pct_unclip = normalize_raster(
        raster,
        method="percentile",
        percentiles=(2.0, 98.0),
        clip=False,
    )
    assert float(np.max(pct_unclip.data[0][valid])) > 1.0
    assert float(np.min(pct_unclip.data[0][valid])) < 0.0

    with pytest.raises(FileExistsError):
        normalize_raster(raster, out_path=out_file, overwrite=False)


def test_normalize_raster_validation_errors(
    synthetic_raster_data: RasterData,
) -> None:
    """Verify ValueError on unknown method or invalid percentiles."""
    with pytest.raises(ValueError, match="Unknown normalization method"):
        normalize_raster(
            synthetic_raster_data,
            method="robust",  # type: ignore[arg-type]
        )

    for bad_pct in ((98.0, 2.0), (50.0, 50.0), (-1.0, 98.0), (2.0, 105.0)):
        with pytest.raises(ValueError, match="percentiles"):
            normalize_raster(
                synthetic_raster_data,
                method="percentile",
                percentiles=bad_pct,
            )


def test_raster_pca_in_memory_windowed_and_variance_modes() -> None:
    """Verify windowed PCA (block_size=24), orthogonality, variance ratio, and modes."""
    raster, valid_mask = _make_correlated_4band_64x64()

    res = raster_pca(
        raster,
        n_components=2,
        n_samples=2000,
        block_size=24,
        random_state=42,
    )

    assert isinstance(res, PCAResult)
    assert res.n_components == 2
    assert res.feature_names == ("B2", "B3", "B4", "B8")
    assert res.n_samples_fit == 2000
    assert res.components.shape == (2, 4)
    assert res.out_path is None
    assert res.raster is not None
    assert res.raster.shape == (2, 64, 64)
    assert res.raster.data.dtype == np.float32
    assert res.raster.descriptions == ("PC1", "PC2")

    # Nodata preserved
    assert np.all(res.raster.data[:, :24, :24] == -9999.0)
    assert np.all(res.raster.data[:, 50:54, 50:54] == -9999.0)

    # Monotonically decreasing explained variance & >90% captured by 2 latent signals
    assert res.explained_variance_ratio[0] >= res.explained_variance_ratio[1]
    assert float(res.cumulative_variance_ratio[-1]) > 0.90

    # PC1 and PC2 should be nearly orthogonal on valid pixels
    pc1 = res.raster.data[0][valid_mask].astype(np.float64)
    pc2 = res.raster.data[1][valid_mask].astype(np.float64)
    assert abs(float(np.corrcoef(pc1, pc2)[0, 1])) < 0.05

    summary_text = res.summary()
    assert "PC1" in summary_text
    assert "PC2" in summary_text
    assert "Total variance explained" in summary_text

    # Float variance threshold (0.95) and n_components=None (all 4 bands)
    res_var = raster_pca(raster, n_components=0.95, block_size=32, random_state=42)
    assert res_var.n_components == 2
    assert float(res_var.cumulative_variance_ratio[-1]) >= 0.95

    res_all = raster_pca(raster, n_components=None, block_size=32, random_state=42)
    assert res_all.n_components == 4
    assert res_all.raster is not None
    assert res_all.raster.descriptions == ("PC1", "PC2", "PC3", "PC4")


def test_raster_pca_standardize_on_imbalanced_scales() -> None:
    """Compare standardize=True vs False when one band has 10,000x larger scale."""
    rng = np.random.default_rng(19)
    b1 = rng.uniform(0.0, 10_000.0, size=(32, 32)).astype(np.float32)
    b2 = rng.uniform(0.0, 1.0, size=(32, 32)).astype(np.float32)
    b3 = rng.uniform(0.0, 1.0, size=(32, 32)).astype(np.float32)
    data = np.stack([b1, b2, b3], axis=0)

    crs = CRS.from_epsg(32749)
    transform = from_origin(400_000.0, 9_200_000.0, 10.0, 10.0)
    raster = RasterData(
        data=data,
        profile={
            "driver": "GTiff",
            "dtype": "float32",
            "nodata": -9999.0,
            "width": 32,
            "height": 32,
            "count": 3,
            "crs": crs,
            "transform": transform,
        },
        crs=crs,
        transform=transform,
        nodata=-9999.0,
    )

    pca_raw = raster_pca(raster, n_components=3, standardize=False, random_state=42)
    pca_std = raster_pca(raster, n_components=3, standardize=True, random_state=42)

    # Without standardization, band 1 dominates nearly 100% of variance
    assert float(pca_raw.explained_variance_ratio[0]) > 0.99
    # With standardization on 3 independent bands, variance is split roughly ~1/3 each
    assert float(pca_std.explained_variance_ratio[0]) < 0.50


def test_raster_pca_file_and_cog_output(tmp_path: Path) -> None:
    """Stream PCA from Path directly to standard GeoTIFF and COG on disk."""
    raster, _ = _make_correlated_4band_64x64()
    in_path = write_raster(
        tmp_path / "scene4.tif",
        raster.data,
        raster.profile,
        nodata=raster.nodata,
        descriptions=raster.descriptions,
    )

    tif_out = tmp_path / "pca_out" / "pca.tif"
    res_tif = raster_pca(
        in_path,
        n_components=2,
        block_size=24,
        out_path=tif_out,
        cog=False,
        random_state=42,
    )
    assert res_tif.raster is None
    assert res_tif.out_path == tif_out
    assert is_cog(tif_out) is False
    reloaded = read_raster(tif_out)
    assert reloaded.shape == (2, 64, 64)
    assert reloaded.descriptions == ("PC1", "PC2")

    cog_out = tmp_path / "pca_out" / "pca_cog.tif"
    res_cog = raster_pca(
        in_path,
        n_components=2,
        block_size=24,
        out_path=cog_out,
        cog=True,
        random_state=42,
    )
    assert res_cog.raster is None
    assert res_cog.out_path == cog_out
    assert is_cog(cog_out) is True
    reloaded_cog = read_raster(cog_out)
    assert reloaded_cog.descriptions == ("PC1", "PC2")

    with pytest.raises(FileExistsError):
        raster_pca(in_path, n_components=2, out_path=cog_out, overwrite=False)


def test_raster_pca_validation_errors() -> None:
    """Verify clear ValueError messages for invalid bands, n_components, all-nodata."""
    raster, _ = _make_correlated_4band_64x64()

    # Single-band raster
    one_band = RasterData(
        data=raster.data[:1].copy(),
        profile={**raster.profile, "count": 1},
        crs=raster.crs,
        transform=raster.transform,
        nodata=raster.nodata,
    )
    with pytest.raises(ValueError, match="at least 2 input bands"):
        raster_pca(one_band)

    # Invalid n_components
    for bad_nc in (0, 5, 1.5, -0.2, True):
        with pytest.raises(ValueError, match="n_components"):
            raster_pca(raster, n_components=bad_nc)

    # All-nodata raster
    all_nd = RasterData(
        data=np.full((4, 16, 16), -9999.0, dtype=np.float32),
        profile={**raster.profile, "height": 16, "width": 16},
        crs=raster.crs,
        transform=raster.transform,
        nodata=-9999.0,
    )
    with pytest.raises(ValueError, match="fewer than the minimum"):
        raster_pca(all_nd, n_components=2)


def test_preprocess_transform_exports() -> None:
    assert {"normalize_raster", "PCAResult", "raster_pca"}.issubset(
        set(rf.preprocess.__all__)
    )
