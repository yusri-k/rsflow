"""Unit tests for rsflow.ml.cluster (unsupervised_cluster and ClusterResult)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from rasterio.crs import CRS
from rasterio.transform import from_origin
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

import rsflow as rf
from rsflow.io import RasterData, is_cog, read_raster, write_raster
from rsflow.ml import ClusterResult, unsupervised_cluster


def _make_3cluster_raster_64x64() -> tuple[RasterData, np.ndarray, np.ndarray]:
    """Create a 64x64 3-band raster with 3 distinct spectral regions and nodata."""
    height, width = 64, 64
    rng = np.random.default_rng(202)
    rows, cols = np.mgrid[0:height, 0:width]

    # 3 spatially distinct regions (0, 1, 2)
    true_labels = np.zeros((height, width), dtype=np.int32)
    true_labels[:, 22:44] = 1
    true_labels[:, 44:] = 2

    data = np.zeros((3, height, width), dtype=np.float32)
    centers = {
        0: (0.06, 0.55, 0.18),  # dense vegetation
        1: (0.04, 0.03, 0.02),  # water
        2: (0.38, 0.30, 0.50),  # bare/urban
    }
    for cid, (c0, c1, c2) in centers.items():
        m = true_labels == cid
        n = int(np.sum(m))
        data[0, m] = c0 + rng.normal(0.0, 0.01, size=n)
        data[1, m] = c1 + rng.normal(0.0, 0.01, size=n)
        data[2, m] = c2 + rng.normal(0.0, 0.01, size=n)

    nodata = -9999.0
    # Full-window nodata corner (24x24) + small interior nodata patch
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
        "count": 3,
        "crs": crs,
        "transform": transform,
    }
    raster = RasterData(
        data=data,
        profile=profile,
        crs=crs,
        transform=transform,
        nodata=nodata,
        descriptions=("B4", "B8", "B11"),
    )
    return raster, true_labels, valid_mask


@pytest.mark.parametrize("algorithm", ["kmeans", "minibatch_kmeans"])
def test_unsupervised_cluster_in_memory_windowed(algorithm: str) -> None:
    """Test kmeans & minibatch_kmeans in memory with non-dividing block_size=24."""
    raster, true_labels, valid_mask = _make_3cluster_raster_64x64()
    total_valid = int(np.sum(valid_mask))

    res = unsupervised_cluster(
        raster,
        n_clusters=3,
        algorithm=algorithm,  # type: ignore[arg-type]
        n_samples=1500,
        block_size=24,
        random_state=42,
    )

    assert isinstance(res, ClusterResult)
    assert res.n_clusters == 3
    assert res.feature_names == ("B4", "B8", "B11")
    assert res.n_samples_fit == 1500
    assert res.inertia is not None and res.inertia >= 0.0
    assert res.out_path is None
    assert res.raster is not None
    assert res.raster.shape == (1, 64, 64)
    assert res.raster.data.dtype == np.int32
    assert res.raster.descriptions == ("cluster",)
    assert sum(res.cluster_counts.values()) == total_valid

    # Nodata regions preserved
    assert np.all(res.raster.data[0, :24, :24] == -9999)
    assert np.all(res.raster.data[0, 50:54, 50:54] == -9999)

    ari = adjusted_rand_score(true_labels[valid_mask], res.raster.data[0][valid_mask])
    assert ari > 0.95


def test_unsupervised_cluster_standardize_effect_on_imbalanced_scales() -> None:
    """Compare standardize=True vs False when band scales differ by 10,000x."""
    height, width = 32, 32
    rng = np.random.default_rng(15)
    # Band 1 (0..1) cleanly separates top/bottom halves (values 0.1 vs 0.9)
    b1 = np.where(np.arange(height)[:, None] < 16, 0.1, 0.9) + rng.normal(
        0.0, 0.02, (height, width)
    )
    # Band 2 (0..10000) separates left/right halves (values 1000 vs 9000)
    b2 = np.where(np.arange(width)[None, :] < 16, 1000.0, 9000.0) + rng.normal(
        0.0, 100.0, (height, width)
    )
    # Four true quadrants (top-left, top-right, bottom-left, bottom-right)
    quadrants = (np.arange(height)[:, None] >= 16).astype(np.int32) * 2 + (
        np.arange(width)[None, :] >= 16
    ).astype(np.int32)

    data = np.stack([b1.astype(np.float32), b2.astype(np.float32)], axis=0)
    crs = CRS.from_epsg(32749)
    transform = from_origin(400_000.0, 9_200_000.0, 10.0, 10.0)
    raster = RasterData(
        data=data,
        profile={
            "driver": "GTiff",
            "dtype": "float32",
            "nodata": -9999.0,
            "width": width,
            "height": height,
            "count": 2,
            "crs": crs,
            "transform": transform,
        },
        crs=crs,
        transform=transform,
        nodata=-9999.0,
    )

    res_std = unsupervised_cluster(
        raster,
        n_clusters=4,
        standardize=True,
        random_state=42,
    )
    res_raw = unsupervised_cluster(
        raster,
        n_clusters=4,
        standardize=False,
        random_state=42,
    )

    assert res_std.raster is not None and res_raw.raster is not None
    ari_std = adjusted_rand_score(quadrants.ravel(), res_std.raster.data[0].ravel())
    ari_raw = adjusted_rand_score(quadrants.ravel(), res_raw.raster.data[0].ravel())
    # Standardized recovers all 4 quadrants; unstandardized is dominated by b2
    assert ari_std > 0.95
    assert ari_std > ari_raw + 0.3


def test_unsupervised_cluster_file_and_cog_output(tmp_path: Path) -> None:
    """Stream clustering from a Path input directly to GeoTIFF and COG on disk."""
    raster, true_labels, valid_mask = _make_3cluster_raster_64x64()
    in_path = write_raster(
        tmp_path / "input.tif",
        raster.data,
        raster.profile,
        nodata=raster.nodata,
        descriptions=raster.descriptions,
    )

    tif_out = tmp_path / "out" / "clusters.tif"
    res_tif = unsupervised_cluster(
        in_path,
        n_clusters=3,
        block_size=24,
        out_path=tif_out,
        cog=False,
        random_state=42,
    )
    assert res_tif.raster is None
    assert res_tif.out_path == tif_out
    assert tif_out.exists()
    assert is_cog(tif_out) is False

    reloaded = read_raster(tif_out)
    assert reloaded.data.dtype == np.int32
    assert reloaded.descriptions == ("cluster",)
    assert (
        adjusted_rand_score(true_labels[valid_mask], reloaded.data[0][valid_mask])
        > 0.95
    )

    cog_out = tmp_path / "out" / "clusters_cog.tif"
    res_cog = unsupervised_cluster(
        in_path,
        n_clusters=3,
        block_size=24,
        out_path=cog_out,
        cog=True,
        random_state=42,
    )
    assert res_cog.raster is None
    assert res_cog.out_path == cog_out
    assert is_cog(cog_out) is True

    with pytest.raises(FileExistsError):
        unsupervised_cluster(
            in_path,
            n_clusters=3,
            out_path=cog_out,
            overwrite=False,
        )


def test_unsupervised_cluster_custom_estimator_and_errors() -> None:
    """Verify custom cloned estimator and validation errors."""
    raster, _, _ = _make_3cluster_raster_64x64()
    user_km = KMeans(n_clusters=3, n_init="auto", random_state=7)
    res = unsupervised_cluster(raster, estimator=user_km, n_samples=500, block_size=32)

    assert res.n_clusters == 3
    assert res.inertia is not None
    assert not hasattr(user_km, "cluster_centers_")  # caller estimator was cloned

    with pytest.raises(ValueError, match="n_clusters"):
        unsupervised_cluster(raster, n_clusters=1)

    with pytest.raises(ValueError, match="algorithm"):
        unsupervised_cluster(
            raster,
            n_clusters=3,
            algorithm="dbscan",  # type: ignore[arg-type]
        )

    with pytest.raises(TypeError, match="fit\\(\\) and predict\\(\\)"):
        unsupervised_cluster(raster, estimator=object())

    # All-nodata raster raises ValueError
    all_nd = RasterData(
        data=np.full((3, 16, 16), -9999.0, dtype=np.float32),
        profile={**raster.profile, "height": 16, "width": 16},
        crs=raster.crs,
        transform=raster.transform,
        nodata=-9999.0,
    )
    with pytest.raises(ValueError, match="fewer than n_clusters"):
        unsupervised_cluster(all_nd, n_clusters=3)


def test_ml_cluster_exports() -> None:
    assert {"ClusterResult", "unsupervised_cluster"}.issubset(set(rf.ml.__all__))
